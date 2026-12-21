from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

HUB_NAME_MAP = {
    "TH_SP15_GEN-APND": "SP15",
    "TH_NP15_GEN-APND": "NP15",
    "TH_ZP26_GEN-APND": "ZP26",
}


def to_pacific_time(timestamps):
    """
    Turn a column of timestamps into proper California-time datetimes.

    California switches between UTC-8 (winter) and UTC-7 (summer). Converting to UTC first 
    and then back to US/Pacific gives a datetime column that handles both offsets.
    """
    return pd.to_datetime(timestamps, utc=True).dt.tz_convert("US/Pacific")


def clean_gridstatus_lmp(df, hubs=None):
    """
    Standardize GridStatus CAISO LMP output for battery dispatch modeling.

    Expected GridStatus columns include:
    Interval Start, Interval End, Market, Location, LMP
    """
    required_cols = ["Interval Start", "Market", "Location", "LMP"]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"GridStatus LMP data is missing columns: {missing}")

    clean = df.copy()
    # CHANGED (timestamp fix): see to_pacific_time() above.
    clean["timestamp"] = to_pacific_time(clean["Interval Start"])
    clean["price"] = pd.to_numeric(clean["LMP"], errors="coerce")
    clean["node"] = clean["Location"].astype(str)
    clean["hub"] = clean["node"].map(HUB_NAME_MAP).fillna(clean["node"])
    clean["market"] = clean["Market"].astype(str)

    clean = clean.dropna(subset=["timestamp", "price"])

    if hubs:
        hub_set = {hub.upper() for hub in hubs}
        clean = clean[clean["hub"].str.upper().isin(hub_set)]

    clean = clean[["timestamp", "hub", "node", "market", "price"]]
    clean = clean.sort_values(["hub", "timestamp"])
    clean = clean.drop_duplicates(subset=["timestamp", "hub", "market"])
    clean = clean.reset_index(drop=True)

    return clean


def clean_caiso_lmp_file(
    raw_file="data/raw/caiso_lmp_gridstatus.csv",
    output_file="data/processed/caiso_lmp_clean.csv",
    hubs=None,
):
    raw_path = PROJECT_ROOT / raw_file
    output_path = PROJECT_ROOT / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"No raw GridStatus LMP file found at {raw_path}")

    raw = pd.read_csv(raw_path)
    clean = clean_gridstatus_lmp(raw, hubs=hubs)
    clean.to_csv(output_path, index=False)

    return clean


def load_clean_prices(file_path="data/processed/caiso_lmp_clean.csv", hub="SP15"):
    prices_path = PROJECT_ROOT / file_path

    if not prices_path.exists():
        raise FileNotFoundError(f"No clean price file found at {prices_path}")

    # CHANGED (timestamp fix): parse_dates broke on mixed DST offsets.
    prices = pd.read_csv(prices_path)
    prices["timestamp"] = to_pacific_time(prices["timestamp"])

    if hub:
        prices = prices[prices["hub"].str.upper() == hub.upper()].copy()

    prices = prices.sort_values("timestamp")
    prices = prices.reset_index(drop=True)

    return prices


if __name__ == "__main__":
    prices = clean_caiso_lmp_file(
        raw_file="data/raw/caiso_lmp_gridstatus.csv",
        output_file="data/processed/caiso_lmp_clean.csv",
        hubs=["SP15", "NP15", "ZP26"],
    )

    print(prices.head())
    print(prices.tail())
    print(prices.groupby("hub")["price"].describe())
