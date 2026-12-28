import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    X = np.asarray(X, dtype = float)
    N = len(X)
    mean = np.mean(X,axis = 0)
    centered = X - mean
    covariance = (centered.T @ centered) / (N-1)
    std = np.sqrt(np.diag(covariance))
    denominator = np.outer(std, std)
    correlation = np.full(covariance.shape, np.nan)
    np.divide(
        covariance,
        denominator,
        out=correlation,
        where=denominator != 0
    )

    return correlation