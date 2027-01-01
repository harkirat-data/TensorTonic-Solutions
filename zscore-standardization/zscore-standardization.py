import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    X = np.asarray(X, dtype = float)
    mean = np.mean(X, axis = axis, keepdims = True)
    std_dev = np.std(X, axis = axis, keepdims = True)

    mask = std_dev > eps
    safe_std = np.where(mask, std_dev , 1)
    z = np.where(mask, (X-mean)/ std_dev, 0)

    return z
    