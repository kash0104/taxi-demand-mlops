from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param, task

PYTHON = "/opt/taxi-venv/bin/python"
MONTH = "{{ logical_date.strftime('%Y-%m') }}"  # the month this run replays, e.g. 2024-02

with DAG(
    dag_id="taxi_monthly_cycle",
    description="A new month of taxi data arrives: build features, check the champion and the data for drift, "
                "retrain and promote only if needed, reload the API.",
    schedule="@monthly",
    start_date=pendulum.datetime(2024, 2, 1, tz="UTC"),
    end_date=pendulum.datetime(2025, 12, 31, tz="UTC"),
    # History is replayed on purpose with a backfill, never just because the DAG was switched on.
    catchup=False,
    # Months must happen in order: March's model is compared with February's champion.
    max_active_runs=1,
    # Each step waits until the same step of the previous month succeeded (or was skipped): a failed
    # February is never skipped over by March. March runs as far as the step that failed in February and
    # waits there; if March skips training, it waits at reload_api instead.
    default_args={"retries": 0, "depends_on_past": True},
    # An operator's override: run with config {"force_retrain": true} to retrain whatever the monitor finds.
    params={"force_retrain": Param(False, type="boolean", description="Retrain even if the monitor finds no reason to")},
    tags=["taxi-demand"],
) as dag:
    ingest_month = BashOperator(
        task_id="ingest_month",
        bash_command=f"{PYTHON} -m taxi_mlops.ingest {MONTH}",
        cwd="/opt/project",
        retries=1,  # downloads can fail on a network blip
        retry_delay=timedelta(minutes=1),
    )
    dbt_build = BashOperator(
        task_id="dbt_build",
        bash_command="/opt/taxi-venv/bin/dbt build",
        cwd="/opt/project/dbt",
    )
    monitor = BashOperator(
        task_id="monitor",
        bash_command=f"{PYTHON} -m taxi_mlops.monitor --month {MONTH}"
                     "{{ ' --force-retrain' if params.force_retrain else '' }}",  # last line = retrain or skip
        cwd="/opt/project",
    )

    @task.branch
    def retrain_or_skip(monitor_said: str) -> str:
        # Anything else means monitor's output changed: stop here rather than quietly skip a retrain.
        if monitor_said not in ("retrain", "skip"):
            raise ValueError(f"monitor's last line should be 'retrain' or 'skip', got {monitor_said!r}")
        return "train" if monitor_said == "retrain" else "reload_api"

    train = BashOperator(
        task_id="train",
        bash_command=f"{PYTHON} -m taxi_mlops.train --holdout-month {MONTH}",  # last line = run ID
        cwd="/opt/project",
    )
    promote = BashOperator(
        task_id="promote",
        # train's last printed line is its run ID; Airflow passes it here, so promote judges exactly
        # this month's model, never some other run that happened to finish later.
        bash_command=f"{PYTHON} -m taxi_mlops.promote --run-id {{{{ ti.xcom_pull(task_ids='train') }}}}",
        cwd="/opt/project",
    )
    reload_api = BashOperator(
        task_id="reload_api",
        bash_command="curl -fsS --max-time 120 -X POST $API_URL/reload",
        retries=1,
        retry_delay=timedelta(minutes=1),
        # Runs after promote, or straight after the branch when training is skipped: either way the API
        # needs the forecast rows dbt just built. A failure anywhere upstream still stops it.
        trigger_rule="none_failed_min_one_success",
    )

    ingest_month >> dbt_build >> monitor
    retrain_or_skip(monitor.output) >> [train, reload_api]
    train >> promote >> reload_api
