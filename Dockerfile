FROM apache/airflow:3.3.2-python3.12

# The project's libraries get their own virtual environment, separate from Airflow's Python, so the
# two can never fight over versions. Airflow tasks call /opt/taxi-venv/bin/python explicitly.
USER root
RUN mkdir -p /opt/project /opt/taxi-venv && chown airflow:root /opt/project /opt/taxi-venv
USER airflow

# Compiling the libraries at build time means tasks never compile them at run time, which is also when
# Evidently's docstrings would print a harmless SyntaxWarning into the task logs.
ENV UV_PROJECT_ENVIRONMENT=/opt/taxi-venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=300 \
    UV_COMPILE_BYTECODE=1
WORKDIR /opt/project
# Only the files that define the libraries: copying anything else (like the README) would make every
# doc edit trigger a full re-download.
COPY --chown=airflow:root pyproject.toml uv.lock .python-version ./
# Libraries only; the project's own code is mounted at /opt/project at runtime (see docker-compose.yml).
# The cache mount keeps downloaded wheels between builds, so a failed or repeated build resumes.
RUN --mount=type=cache,target=/home/airflow/.cache/uv,uid=50000,gid=0 \
    uv sync --frozen --no-install-project --no-dev
