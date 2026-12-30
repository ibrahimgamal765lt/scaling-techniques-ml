import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def _masked_abs(A):
    """Absolute values with zeros replaced by NaN (so they are ignored)."""
    absA = np.abs(np.asarray(A, dtype=float))
    return np.where(absA > 0, absA, np.nan)


def _safe(f):
    """Rows with no non-zero entries keep factor 1 (nothing to scale)."""
    f = np.asarray(f, dtype=float)
    f[~np.isfinite(f) | (f <= 0)] = 1.0
    return f


def factors_equilibration(A):
    # r_i = 1 / max_j |a_ij|
    M = _masked_abs(A)
    with np.errstate(all="ignore"):
        return _safe(1.0 / np.nanmax(M, axis=1))


def factors_arithmetic(A):
    # r_i = n_i / sum_j |a_ij|     (n_i = number of non-zeros in row i)
    M = _masked_abs(A)
    n = np.sum(~np.isnan(M), axis=1)
    with np.errstate(all="ignore"):
        return _safe(n / np.nansum(M, axis=1))


def factors_geometric(A):
    # r_i = (max_j |a_ij| * min_j |a_ij|)^(-1/2)
    M = _masked_abs(A)
    with np.errstate(all="ignore"):
        return _safe(1.0 / np.sqrt(np.nanmax(M, axis=1) * np.nanmin(M, axis=1)))


def factors_debuchet1(A):
    # r_i = ( sum 1/|a_ij|  /  sum |a_ij| )^(1/2)
    M = _masked_abs(A)
    with np.errstate(all="ignore"):
        return _safe(np.sqrt(np.nansum(1.0 / M, axis=1) / np.nansum(M, axis=1)))


def factors_debuchet2(A):
    # r_i = ( sum (1/|a_ij|)^2  /  sum |a_ij|^2 )^(1/4)
    M = _masked_abs(A)
    with np.errstate(all="ignore"):
        return _safe((np.nansum(1.0 / M ** 2, axis=1) / np.nansum(M ** 2, axis=1)) ** 0.25)


def factors_lp1(A):
    # r_i = 1 / median_j |a_ij|
    M = _masked_abs(A)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return _safe(1.0 / np.nanmedian(M, axis=1))


def factors_lp2(A):
    # r_i = 1 / ( prod_j |a_ij| )^(1/n_i)  = 1 / geometric mean of ALL non-zeros
    M = _masked_abs(A)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return _safe(1.0 / np.exp(np.nanmean(np.log(M), axis=1)))


# de Buchet (p = inf) and Lp-norm (p = inf) are, as stated in the lecture,
# the same technique as the geometric mean.
factors_debuchet_inf = factors_geometric
factors_lp_inf = factors_geometric

FACTOR_RULES = {
    "equilibration": factors_equilibration,
    "arithmetic_mean": factors_arithmetic,
    "geometric_mean": factors_geometric,
    "debuchet_p1": factors_debuchet1,
    "debuchet_p2": factors_debuchet2,
    "debuchet_pinf": factors_debuchet_inf,
    "lp_norm_p1": factors_lp1,
    "lp_norm_p2": factors_lp2,
    "lp_norm_pinf": factors_lp_inf,
}

# Display names in the order of the lecture / results template
TECHNIQUES = {
    "baseline": "Baseline (no scaling)",
    "norm_01": "Normalisation [0, 1]",
    "norm_m11": "Normalisation [-1, 1]",
    "equilibration": "Equilibration",
    "arithmetic_mean": "Arithmetic Mean",
    "geometric_mean": "Geometric Mean",
    "debuchet_p1": "de Buchet (p = 1)",
    "debuchet_p2": "de Buchet (p = 2)",
    "debuchet_pinf": "de Buchet (p = inf)",
    "ibm_mpsx": "IBM MPSX",
    "lp_norm_p1": "Lp-norm (p = 1)",
    "lp_norm_p2": "Lp-norm (p = 2)",
    "lp_norm_pinf": "Lp-norm (p = inf)",
    "zscore": "Standard Z-score",
}


def ibm_criterion(A):
    A = np.asarray(A, dtype=float)
    nz = A[A != 0]
    if nz.size == 0:
        return 0.0
    return (np.sum(nz ** 2) - np.sum(np.abs(nz)) ** 2 / nz.size) / nz.size


class LectureScaler(BaseEstimator, TransformerMixin):
    """Apply one of the lecture's scaling techniques.

    Parameters
    ----------
    technique : str   one of the keys of TECHNIQUES
    mode      : 'rowcol' (default), 'row' or 'col'
    eps       : tolerance of the IBM MPSX stopping test (lecture: 10)
    max_passes: maximum geometric-mean passes in IBM MPSX (lecture: 4)
    """

    def __init__(self, technique="equilibration", mode="rowcol", eps=10.0, max_passes=4):
        self.technique = technique
        self.mode = mode
        self.eps = eps
        self.max_passes = max_passes

    # ---- small building blocks ------------------------------------------
    @staticmethod
    def _row_step(A, rule):
        r = rule(A)
        return A * r[:, None]

    @staticmethod
    def _col_factors(A, rule):
        return rule(A.T)

    def _use_rows(self):
        return self.mode in ("rowcol", "row")

    def _use_cols(self):
        return self.mode in ("rowcol", "col")

    # ---- range-based helpers (normalisation / z-score) --------------------
    def _row_range(self, A):
        """Per-sample (row) version of normalisation / z-score."""
        if self.technique == "zscore":
            mu = A.mean(axis=1, keepdims=True)
            sd = A.std(axis=1, keepdims=True)
            return (A - mu) / np.where(sd > 0, sd, 1.0)
        mn = A.min(axis=1, keepdims=True)
        rg = A.max(axis=1, keepdims=True) - mn
        A = (A - mn) / np.where(rg > 0, rg, 1.0)
        return A * (self.hi_ - self.lo_) + self.lo_

    # ---- fit --------------------------------------------------------------
    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float).copy()
        t = self.technique
        # list of ('row', rule) / ('col', factors) to replay on new data
        self.steps_ = []

        if t == "baseline":
            return self

        if t in RANGE_TECHNIQUES:
            # a' = (a - min)/(max - min) [* 2 - 1]   or   z = (a - mean)/std
            self.lo_, self.hi_ = (-1.0, 1.0) if t == "norm_m11" else (0.0, 1.0)
            if self._use_rows():
                A = self._row_range(A)
            if self._use_cols():  # column statistics learned on TRAINING data only
                if t == "zscore":
                    self.mu_ = A.mean(axis=0)
                    sd = A.std(axis=0)
                    self.sd_ = np.where(sd > 0, sd, 1.0)
                else:
                    self.min_ = A.min(axis=0)
                    rng = A.max(axis=0) - self.min_
                    self.rng_ = np.where(rng > 0, rng, 1.0)
            return self

        if t in FACTOR_RULES:
            self._fit_factor_pass(A, FACTOR_RULES[t])
            return self

        if t == "ibm_mpsx":
            # geometric mean (up to max_passes, or until the variance test
            # passes), then equilibration -- the lecture's algorithm
            geo, equ = FACTOR_RULES["geometric_mean"], FACTOR_RULES["equilibration"]
            self.n_geo_passes_ = 0
            for _ in range(self.max_passes):
                A = self._fit_factor_pass(A, geo)
                self.n_geo_passes_ += 1
                if ibm_criterion(A) < self.eps:
                    break
            self._fit_factor_pass(A, equ)
            return self

        raise ValueError(f"Unknown technique: {t}")

    def _fit_factor_pass(self, A, rule):
        """One row pass then one column pass; remembers what to replay."""
        if self._use_rows():
            A = self._row_step(A, rule)
            self.steps_.append(("row", rule))
        if self._use_cols():
            s = self._col_factors(A, rule)
            A = A * s[None, :]
            self.steps_.append(("col", s))
        return A

    # ---- transform ---------------------------------------------------------
    def transform(self, X):
        A = np.asarray(X, dtype=float).copy()
        t = self.technique
        if t == "baseline":
            return A
        if t in RANGE_TECHNIQUES:
            if self._use_rows():
                A = self._row_range(A)
            if self._use_cols():
                if t == "zscore":
                    A = (A - self.mu_) / self.sd_
                else:
                    A = (A - self.min_) / self.rng_ * \
                        (self.hi_ - self.lo_) + self.lo_
            return A
        for kind, obj in self.steps_:
            if kind == "row":
                # recomputed from the sample itself
                A = self._row_step(A, obj)
            else:
                # factors learned on training data
                A = A * obj[None, :]
        return A


RANGE_TECHNIQUES = ("norm_01", "norm_m11", "zscore")


def default_mode(technique):
    return "col" if technique in RANGE_TECHNIQUES else "rowcol"
