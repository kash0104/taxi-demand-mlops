from taxi_mlops import config


def test_project_root_contains_pyproject():
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()


def test_data_paths_live_under_data_dir():
    for p in (config.RAW_DIR, config.PEEK_DIR, config.WAREHOUSE_PATH):
        assert config.DATA_DIR in p.parents


def test_trip_url_template_formats_month():
    assert config.TRIP_URL_TEMPLATE.format(month="2024-01").endswith(
        "/yellow_tripdata_2024-01.parquet"
    )
