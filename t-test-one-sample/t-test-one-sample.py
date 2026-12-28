import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    x = np.asarray(x, dtype = float)
    n = len(x)
    mean = np.mean(x)
    s = np.sqrt(
        1/(n-1) * np.sum((x - mean)**2) 
    )
    if s == 0:
        if mean == mu0:
            return 0.0
    t_statistic = (mean - mu0) / (s / np.sqrt(n))

    return float(t_statistic)