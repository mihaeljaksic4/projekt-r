import numpy as np


def logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Stable log(sum(exp(a))). Returns -inf when all terms are -inf."""
    a = np.asarray(a, dtype=float)
    maximum = np.max(a, axis=axis, keepdims=True)
    safe_max = np.where(np.isfinite(maximum), maximum, 0.0)
    with np.errstate(under="ignore", divide="ignore"):
        result = safe_max + np.log(
            np.sum(np.exp(a - safe_max), axis=axis, keepdims=True)
        )
    if axis is None:
        return np.asarray(result).reshape(())
    return np.squeeze(result, axis=axis)


def gaussian_logpdf(
    x: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    one = arr.ndim == 1
    if one:
        arr = arr[None, :]

    known = np.isfinite(arr)
    out = np.zeros((len(arr), len(means)))

    for observed in np.unique(known, axis=0):
        d = int(observed.sum())
        if d == 0:
            continue

        rows = np.all(known == observed, axis=1)
        values = arr[rows][:, observed]

        for k, (mu, covariance) in enumerate(zip(means, covariances)):
            diff = values - mu[observed]
            cov = covariance[np.ix_(observed, observed)]
            L = np.linalg.cholesky(cov)

            y = np.linalg.solve(L, diff.T)
            log_det = 2 * np.log(np.diag(L)).sum()
            out[rows, k] = -0.5 * (
                d * np.log(2 * np.pi) + log_det + np.sum(y**2, axis=0)
            )

    return out[0] if one else out
