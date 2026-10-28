import time

import duckdb

from taxi_mlops.config import WAREHOUSE_PATH


def main() -> None:
    if not WAREHOUSE_PATH.exists():
        raise SystemExit(f"No warehouse at {WAREHOUSE_PATH}. Build it first: cd dbt && uv run dbt build")
    # The UI needs a writable session for its own notebooks, so the session is in-memory and only the
    # warehouse is attached read-only: nothing done in the UI can change it. While it's attached, DuckDB
    # lets no other process write to the file, so stop this (Ctrl-C) before running dbt build.
    con = duckdb.connect()
    con.execute(f"ATTACH '{WAREHOUSE_PATH}' AS warehouse (READ_ONLY)")
    con.execute("USE warehouse")
    con.sql("CALL start_ui()")
    print("DuckDB UI is open at http://localhost:4213 (warehouse attached read-only).")
    print("Press Ctrl-C to stop it — always stop it before running dbt build.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        con.close()


if __name__ == "__main__":
    main()
