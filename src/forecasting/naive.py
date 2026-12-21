import numpy as np


class NaiveForecaster:
    """Forecast each hour of tomorrow as that hour's average over the last few days."""

    name = "naive"

    def __init__(self, days=7):
        self.days = days

    def predict(self, past_prices):
        recent = past_prices.iloc[-24 * self.days:]
        by_hour = recent.groupby(recent.index.hour).mean()

        # Fill any missing hour (e.g. 2am on the spring-forward day).
        by_hour = by_hour.reindex(range(24)).ffill().bfill()

        return by_hour.to_numpy(dtype=float), None
