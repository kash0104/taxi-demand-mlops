import argparse
import shutil
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from taxi_mlops.config import RAW_DIR, TRIP_URL_TEMPLATE, ZONES_URL
from taxi_mlops.months import month_range

TIMEOUT_SECONDS = 60


def trip_url(month: str) -> str:
    return TRIP_URL_TEMPLATE.format(month=month)


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Write to a side file and rename only once it's verified complete, so a failed
    # download never leaves a broken file that later runs would skip as "already present".
    part = dest.with_name(dest.name + ".part")
    try:
        request = Request(url, headers={"User-Agent": "taxi-demand-mlops"})
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f)
            expected_size = response.headers.get("Content-Length")
        _check_complete(url, part, expected_size, is_parquet=dest.suffix == ".parquet")
    except HTTPError as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url}: HTTP {e.code}. "
            "NYC TLC publishes each month about 2 months late, so check that the month exists."
        ) from e
    except URLError as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Could not reach {url}: {e.reason}. Check your internet connection.") from e
    except TimeoutError as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Timed out downloading {url}. Run the command again to retry.") from e
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.rename(dest)
    return dest


def _check_complete(url: str, part: Path, expected_size: str | None, is_parquet: bool) -> None:
    # A server that closes the connection early doesn't raise an error in Python,
    # so compare against the size it promised.
    size = part.stat().st_size
    if expected_size is not None and size != int(expected_size):
        raise RuntimeError(
            f"Download of {url} was cut short: got {size:,} of {int(expected_size):,} bytes. "
            "Run the command again to retry."
        )
    # Every Parquet file starts and ends with the bytes PAR1. Anything else is
    # probably an HTML page, e.g. a Wi-Fi login screen.
    if is_parquet:
        with part.open("rb") as f:
            head = f.read(4)
            f.seek(max(size - 4, 0))
            tail = f.read(4)
        if size < 8 or head != b"PAR1" or tail != b"PAR1":
            raise RuntimeError(f"{url} returned something that is not a Parquet file. Check you're online and retry.")


def download_month(month: str, dest_dir: Path = RAW_DIR) -> Path:
    return download(trip_url(month), dest_dir / f"yellow_tripdata_{month}.parquet")


def download_zones(dest_dir: Path = RAW_DIR) -> Path:
    return download(ZONES_URL, dest_dir / "taxi_zone_lookup.csv")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download NYC yellow-taxi trip files.")
    parser.add_argument("start", help="first month, YYYY-MM")
    parser.add_argument("end", nargs="?", help="last month, YYYY-MM (defaults to start)")
    parser.add_argument("--dest", type=Path, default=RAW_DIR, help="folder to save into")
    args = parser.parse_args(argv)

    try:
        months = month_range(args.start, args.end or args.start)
    except ValueError as e:
        parser.error(str(e))
    existing = set(args.dest.glob("*"))

    def report(path: Path) -> None:
        status = "already present" if path in existing else "downloaded"
        print(f"{status:>15}  {path.name}")

    try:
        report(download_zones(args.dest))
        for month in months:
            report(download_month(month, args.dest))
    except RuntimeError as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
