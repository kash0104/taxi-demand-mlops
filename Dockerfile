FROM apache/airflow:3.3.2-python3.12

# The project's libraries get their own virtual environment, separate from Airflow's Python, so the
# two can never fight over versions. Airflow tasks call /opt/taxi-venv/bin/python explicitly.
USER root
RUN mkdir -p /opt/project /opt/taxi-venv && chown airflow:root /opt/project /opt/taxi-venv
USER airflow

ENV UV_PROJECT_ENVIRONMENT=/opt/taxi-venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
WORKDIR /opt/project
COPY --chown=airflow:root pyproject.toml uv.lock README.md .python-version ./
# Libraries only; the project's own code is mounted at /opt/project at runtime (see docker-compose.yml).
RUN uv sync --frozen --no-install-project --no-dev
