"""Download regular-season Statcast pitch data, one CSV per season.

Usage: python scripts/download_statcast.py 2021 2022 2023 2024 2025 2026
"""
import sys
from pathlib import Path

import pybaseball
from pybaseball import statcast

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

SEASON_DATES = {  # opening day -> last regular-season day
    2021: ("2021-04-01", "2021-10-03"),
    2022: ("2022-04-07", "2022-10-05"),
    2023: ("2023-03-30", "2023-10-01"),
    2024: ("2024-03-20", "2024-09-30"),
    2025: ("2025-03-18", "2025-09-28"),
    # wide window; non-regular-season rows are dropped by the ETL (game_type == "R")
    2026: ("2026-03-15", "2026-10-05"),
}


def main(years):
    pybaseball.cache.enable()
    RAW.mkdir(parents=True, exist_ok=True)
    for y in years:
        out = RAW / f"statcast_{y}.csv"
        if out.exists():
            print(f"{out} exists, skipping")
            continue
        start, end = SEASON_DATES[y]
        df = statcast(start_dt=start, end_dt=end)
        df.to_csv(out, index=False)
        print(f"wrote {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2021, 2022, 2023, 2024, 2025, 2026])
