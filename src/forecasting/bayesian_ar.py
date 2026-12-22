import numpy as np

LAGS = (1, 24, 168)  # 1 hour ago, same hour yesterday, same hour last week


class BayesianARForecaster:
    """
    Bayesian linear regression on transformed prices z:

        z(t) = w0 + w1*z(t-1) + w24*z(t-24) + w168*z(t-168) + hour-of-day effect + noise

    Normal-Inverse-Gamma prior, so the posterior over weights and noise is
    closed-form. Same transform as the GP (median/MAD, then arcsinh).
    """

    def __init__(self, window_days=21, n_samples=1000, prior_variance=10.0,
                 prior_a=1.0, prior_b=0.1, seed=0):
        # Total history used, lags included; training rows start 168h in.
        self.window_days = window_days
        self.name = f"bayesian_ar_{window_days}d"
        self.n_samples = n_samples
        self.prior_variance = prior_variance  # prior weight variance (prior mean 0)
        self.prior_a = prior_a  # Inverse-Gamma prior on noise variance
        self.prior_b = prior_b
        self.rng = np.random.default_rng(seed)

    def _transform(self, prices):
        self.center = np.median(prices)
        self.scale = max(np.median(np.abs(prices - self.center)), 1.0)
        return np.arcsinh((prices - self.center) / self.scale)

    def _untransform(self, z):
        return self.center + self.scale * np.sinh(z)

    @staticmethod
    def _features(lag_values, hours):
        """Rows of [1, lag1, lag24, lag168, hour dummies 1..23]."""
        hour_dummies = (np.asarray(hours)[:, None] == np.arange(1, 24)).astype(float)
        intercept = np.ones((len(hours), 1))
        return np.hstack([intercept, lag_values, hour_dummies])

    def _fit(self, X, y):
        """Normal-Inverse-Gamma posterior: weight mean/cov and noise a, b."""
        n, k = X.shape
        prior_precision = np.eye(k) / self.prior_variance

        precision = prior_precision + X.T @ X
        cov = np.linalg.inv(precision)          # scaled by noise variance
        mean = cov @ (X.T @ y)
        a = self.prior_a + n / 2
        b = self.prior_b + 0.5 * (y @ y - mean @ precision @ mean)
        return mean, cov, a, b

    def predict(self, past_prices):
        max_lag = max(LAGS)
        recent = past_prices.iloc[-24 * self.window_days:]
        z = self._transform(recent.to_numpy(dtype=float))
        hours = recent.index.hour.to_numpy()

        # Training rows: hours with all lags inside the window.
        rows = np.arange(max_lag, len(z))
        lag_values = np.column_stack([z[rows - lag] for lag in LAGS])
        X = self._features(lag_values, hours[rows])
        y = z[rows]

        mean, cov, a, b = self._fit(X, y)

        # Sample (weights, noise variance) from the posterior.
        S = self.n_samples
        noise_var = b / self.rng.gamma(a, size=S)
        chol = np.linalg.cholesky(cov)
        w = mean + np.sqrt(noise_var)[:, None] * (self.rng.standard_normal((S, len(mean))) @ chol.T)

        # Recursive forecast: lag 1 for hour h is the path's own value at h-1.
        # One path per posterior sample, so uncertainty compounds over the day.
        T = len(z)
        paths = np.tile(z, (S, 1))
        paths = np.hstack([paths, np.zeros((S, 24))])

        for h in range(24):
            t = T + h
            lag_values = np.column_stack([paths[:, t - lag] for lag in LAGS])
            x = self._features(lag_values, np.full(S, h))
            noise = np.sqrt(noise_var) * self.rng.standard_normal(S)
            paths[:, t] = np.sum(x * w, axis=1) + noise

        prices = self._untransform(paths[:, T:])
        return prices.mean(axis=0), prices.std(axis=0)
