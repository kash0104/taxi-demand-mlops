import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PYTHON = "/opt/taxi-venv/bin/python"
MONTH = "{{ logical_date.strftime('%Y-%m') }}"  # the month this run replays, e.g. 2024-02

with DAG(
    dag_id="taxi_monthly_cycle",
    description="A new month of taxi data arrives: build features, train, promote if better, reload the API.",
    schedule="@monthly",
    start_date=pendulum.datetime(2024, 2, 1, tz="UTC"),
    end_date=pendulum.datetime(2025, 12, 31, tz="UTC"),
    # History is replayed on purpose with a backfill, never just because the DAG was switched on.
    catchup=False,
    # Months must happen in order: March's model is compared with February's champion.
    max_active_runs=1,
    default_args={"retries": 0},
    tags=["taxi-demand"],
) as dag:
    ingest_month = BashOperator(
        task_id="ingest_month",
        bash_command=f"{PYTHON} -m taxi_mlops.ingest {MONTH}",
        cwd="/opt/project",
    )
    dbt_build = BashOperator(
        task_id="dbt_build",
        bash_command="/opt/taxi-venv/bin/dbt build",
        cwd="/opt/project/dbt",
    )
    train = BashOperator(
        task_id="train",
        bash_command=f"{PYTHON} -m taxi_mlops.train --holdout-month {MONTH}",
        cwd="/opt/project",
    )
    promote = BashOperator(
        task_id="promote",
        bash_command=f"{PYTHON} -m taxi_mlops.promote",
        cwd="/opt/project",
    )
    reload_api = BashOperator(
        task_id="reload_api",
        bash_command="curl -fsS -X POST $API_URL/reload",
    )

    ingest_month >> dbt_build >> train >> promote >> reload_api
