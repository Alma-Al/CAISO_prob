import numpy as np


class NaiveForecaster:
    """Forecast each hour of tomorrow as that hour's average over the last few days."""

    def __init__(self, days=7):
        self.days = days
        self.name = f"naive_{days}d"

    def predict(self, past_prices):
        recent = past_prices.iloc[-24 * self.days:]
        by_hour = recent.groupby(recent.index.hour).mean()

        # Fill hours missing from the window (e.g. 2am on spring-forward day).
        by_hour = by_hour.reindex(range(24)).ffill().bfill()

        return by_hour.to_numpy(dtype=float), None


class FlatForecaster:
    """Forecast every hour as the overall average of the last few days (no daily shape)."""

    def __init__(self, days=7):
        self.days = days
        self.name = f"flat_{days}d"

    def predict(self, past_prices):
        recent = past_prices.iloc[-24 * self.days:]
        return np.full(24, recent.mean()), None
