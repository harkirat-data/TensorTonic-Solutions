import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    N = len(X)
    X_c= X - np.mean(X, axis = 0)
    covar = X_c.T @ X_c / (N-1)

    return covar
    pass