import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Caps extreme outliers using quantiles learned strictly on X_train.
    Skips binary/low-cardinality count columns so rare delinquency flags stay intact.
    """

    def __init__(self, lower_q=0.001, upper_q=0.995, min_unique=20):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.min_unique = min_unique

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.lower_ = np.full(self.n_features_in_, -np.inf, dtype=np.float64)
        self.upper_ = np.full(self.n_features_in_, np.inf, dtype=np.float64)

        for j in range(self.n_features_in_):
            col = X[:, j]
            valid = col[~np.isnan(col)]
            if len(np.unique(valid)) > self.min_unique:
                lo = np.quantile(valid, self.lower_q)
                hi = np.quantile(valid, self.upper_q)
                if hi > lo:
                    self.lower_[j] = lo
                    self.upper_[j] = hi
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.clip(X, self.lower_, self.upper_)


class SafeLog1p(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Applies ln(1 + max(x, 0)) to compress heavy right-skew safely without NaNs."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.log1p(np.maximum(X, 0.0))
