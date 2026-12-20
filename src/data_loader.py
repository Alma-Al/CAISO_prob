from pathlib import Path

import pandas as pd
from gridstatus import CAISO
from gridstatus.base import Markets


PROJECT_ROOT = Path(__file__).resolve().parents[1]

GRIDSTATUS_MARKETS = {
    "DAM": Markets.DAY_AHEAD_HOURLY,
    "DAY_AHEAD_HOURLY": Markets.DAY_AHEAD_HOURLY,
    "RT15": Markets.REAL_TIME_15_MIN,
    "REAL_TIME_15_MIN": Markets.REAL_TIME_15_MIN,
    "RT5": Markets.REAL_TIME_5_MIN,
    "REAL_TIME_5_MIN": Markets.REAL_TIME_5_MIN,
}

DEFAULT_TRADING_HUBS = [
    "TH_NP15_GEN-APND",
    "TH_SP15_GEN-APND",
    "TH_ZP26_GEN-APND",
]


def normalize_market(market):
    market_key = str(market).upper()

    if market_key not in GRIDSTATUS_MARKETS:
        valid = ", ".join(sorted(GRIDSTATUS_MARKETS))
        raise ValueError(f"Unsupported market '{market}'. Use one of: {valid}")

    return GRIDSTATUS_MARKETS[market_key]


def download_caiso_lmp(
    start_date,
    end_date,
    market="DAM",
    locations=None,
    output_file="data/raw/caiso_lmp_gridstatus.csv",
    sleep=1,
    verbose=False,
):
    """
    Download CAISO LMP data with GridStatus and save the raw result.

    GridStatus defaults to CAISO trading hubs when locations is None. For this
    battery project, explicit hub locations keep downloads much smaller than
    all-node CAISO OASIS pulls.
    """
    output_path = PROJECT_ROOT / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if locations is None:
        locations = DEFAULT_TRADING_HUBS

    caiso = CAISO()
    df = caiso.get_lmp(
        date=pd.Timestamp(start_date),
        end=pd.Timestamp(end_date),
        market=normalize_market(market),
        locations=locations,
        sleep=sleep,
        verbose=verbose,
    )

    df.to_csv(output_path, index=False)
    return output_path


def load_raw_lmp(raw_file="data/raw/caiso_lmp_gridstatus.csv"):
    raw_path = PROJECT_ROOT / raw_file

    if not raw_path.exists():
        raise FileNotFoundError(f"No raw GridStatus LMP file found at {raw_path}")

    return pd.read_csv(raw_path)


if __name__ == "__main__":
    path = download_caiso_lmp(
        start_date="2024-01-01",
        end_date="2024-01-02",
        market="DAM",
        locations=["TH_SP15_GEN-APND"],
    )

    print(f"Saved raw CAISO LMP data to {path}")
