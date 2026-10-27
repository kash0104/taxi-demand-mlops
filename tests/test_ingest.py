import io
from urllib.error import HTTPError

import pytest

from taxi_mlops import ingest


class FakeUrlopen:
    def __init__(self, body=b"data", error=None):
        self.body = body
        self.error = error
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return io.BytesIO(self.body)


class StreamThatDies(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def read(self, *args):
        self.reads += 1
        if self.reads == 1:
            return b"partial"
        raise OSError("connection reset")


def test_trip_url():
    assert ingest.trip_url("2024-01") == (
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
    )


def test_download_writes_file(tmp_path, monkeypatch):
    fake = FakeUrlopen(b"data")
    monkeypatch.setattr(ingest, "urlopen", fake)
    dest = tmp_path / "f.parquet"

    assert ingest.download("https://example.test/f.parquet", dest) == dest

    assert dest.read_bytes() == b"data"
    assert not (tmp_path / "f.parquet.part").exists()
    assert fake.requests[0].get_header("User-agent") == "taxi-demand-mlops"


def test_download_skips_existing_file(tmp_path, monkeypatch):
    fake = FakeUrlopen(b"new")
    monkeypatch.setattr(ingest, "urlopen", fake)
    dest = tmp_path / "f.parquet"
    dest.write_bytes(b"old")

    ingest.download("https://example.test/f.parquet", dest)

    assert dest.read_bytes() == b"old"
    assert fake.requests == []


def test_download_http_error_is_clear(tmp_path, monkeypatch):
    url = "https://example.test/yellow_tripdata_2030-01.parquet"
    monkeypatch.setattr(ingest, "urlopen", FakeUrlopen(error=HTTPError(url, 403, "Forbidden", {}, None)))
    dest = tmp_path / "f.parquet"

    with pytest.raises(RuntimeError, match="403") as excinfo:
        ingest.download(url, dest)

    assert url in str(excinfo.value)
    assert not dest.exists()
    assert not (tmp_path / "f.parquet.part").exists()


def test_interrupted_download_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "urlopen", lambda request: StreamThatDies())
    dest = tmp_path / "f.parquet"

    with pytest.raises(OSError):
        ingest.download("https://example.test/f.parquet", dest)

    assert not dest.exists()
    assert not (tmp_path / "f.parquet.part").exists()


def test_main_downloads_zones_and_each_month(tmp_path, monkeypatch):
    fake = FakeUrlopen(b"data")
    monkeypatch.setattr(ingest, "urlopen", fake)

    ingest.main(["2023-12", "2024-01", "--dest", str(tmp_path)])

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "taxi_zone_lookup.csv",
        "yellow_tripdata_2023-12.parquet",
        "yellow_tripdata_2024-01.parquet",
    ]


def test_main_rejects_bad_month_with_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        ingest.main(["2024-13", "--dest", str(tmp_path)])

    assert "YYYY-MM" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_main_reports_unpublished_month_without_traceback(tmp_path, monkeypatch, capsys):
    url_error = HTTPError("https://example.test", 403, "Forbidden", {}, None)
    monkeypatch.setattr(ingest, "urlopen", FakeUrlopen(error=url_error))

    with pytest.raises(SystemExit) as excinfo:
        ingest.main(["2030-01", "--dest", str(tmp_path)])

    assert excinfo.value.code != 0
    assert "HTTP 403" in capsys.readouterr().err
