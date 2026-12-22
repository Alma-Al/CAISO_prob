import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel as C,
    ExpSineSquared,
    Matern,
    WhiteKernel,
)


def make_kernel(daily_only=False):
    """
    price ~ daily shape + weekly shape + short-term drift + noise
    (daily_only=True: daily shape + noise)

    Amplitudes C() and length scales are fit; periods are fixed at 24h / 168h.
    """
    # 24h periodic shape, allowed to evolve slowly (RBF envelope).
    daily = (
        C(1.0, (1e-2, 1e2))
        * ExpSineSquared(length_scale=1.0, periodicity=24.0,
                         length_scale_bounds=(0.1, 10.0), periodicity_bounds="fixed")
        * RBF(length_scale=24.0 * 7, length_scale_bounds=(24.0, 24.0 * 60))
    )

    # Weekday vs weekend pattern.
    weekly = (
        C(0.3, (1e-3, 1e2))
        * ExpSineSquared(length_scale=1.0, periodicity=168.0,
                         length_scale_bounds=(0.1, 10.0), periodicity_bounds="fixed")
    )

    # Short-term level drift.
    drift = C(0.3, (1e-3, 1e2)) * Matern(length_scale=12.0, length_scale_bounds=(1.0, 24.0 * 7), nu=2.5)

    noise = WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1.0))

    if daily_only:
        return daily + noise

    return daily + weekly + drift + noise


class GPForecaster:
    """
    GP on the last `window_days` of transformed prices, with time (hours) as
    the only input. Refit daily, warm-started from the previous fit's kernel.
    """

    def __init__(self, window_days=21, n_restarts=2, n_samples=1000, seed=0, daily_only=False):
        self.window_days = window_days
        self.daily_only = daily_only
        self.name = f"gp_daily_{window_days}d" if daily_only else f"gp_{window_days}d"
        self.n_restarts = n_restarts
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)
        self._kernel = None  # fitted kernel from the previous day

    def _transform(self, prices):
        # Robust scaling (median/MAD), then arcsinh: ~linear near zero,
        # log-like for spikes, defined for negative prices.
        self.center = np.median(prices)
        self.scale = max(np.median(np.abs(prices - self.center)), 1.0)
        return np.arcsinh((prices - self.center) / self.scale)

    def _untransform(self, z):
        return self.center + self.scale * np.sinh(z)

    def predict(self, past_prices):
        recent = past_prices.iloc[-24 * self.window_days:]

        # Hours since window start, from timestamps (DST-safe).
        hours = (recent.index - recent.index[0]) / pd.Timedelta(hours=1)
        X = np.asarray(hours, dtype=float).reshape(-1, 1)
        X_next = X[-1, 0] + np.arange(1, 25, dtype=float).reshape(-1, 1)

        y = self._transform(recent.to_numpy(dtype=float))

        first_fit = self._kernel is None
        gp = GaussianProcessRegressor(
            kernel=make_kernel(self.daily_only) if first_fit else self._kernel,
            normalize_y=True,
            n_restarts_optimizer=self.n_restarts if first_fit else 0,
            random_state=0,
        )

        # Silence bound-hit warnings from the hyperparameter optimizer.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(X, y)

        self._kernel = gp.kernel_

        mean_z, std_z = gp.predict(X_next, return_std=True)

        # Back-transform by sampling; sinh(mean_z) would be the median, not the mean.
        samples = self.rng.normal(mean_z, std_z, size=(self.n_samples, 24))
        prices = self._untransform(samples)

        return prices.mean(axis=0), prices.std(axis=0)
