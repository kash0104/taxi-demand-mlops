import datetime
import re


def parse_month(text: str) -> datetime.date:
    if not re.fullmatch(r"\d{4}-\d{2}", text) or not 1 <= int(text[5:]) <= 12:
        raise ValueError(f"Expected a month as YYYY-MM, got {text!r}")
    return datetime.date(int(text[:4]), int(text[5:]), 1)


def month_range(start: str, end: str) -> list[str]:
    current, last = parse_month(start), parse_month(end)
    if current > last:
        raise ValueError(f"Start month {start} is after end month {end}")
    months = []
    while current <= last:
        months.append(current.strftime("%Y-%m"))
        current = (current + datetime.timedelta(days=32)).replace(day=1)
    return months


def add_months(month: str, n: int) -> str:
    start = parse_month(month)
    index = start.year * 12 + start.month - 1 + n
    return f"{index // 12:04d}-{index % 12 + 1:02d}"
