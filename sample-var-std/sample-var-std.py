import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    x = np.asarray(x, dtype = float)

    n = len(x)
    mean = np.mean(x)

    var = 1 / (n-1) * np.sum((x - mean) ** 2)
    std_dev = np.sqrt(1/(n-1) * np.sum((x - mean) ** 2))
    
    return {
        "variance":var,
        "standard_deviation":std_dev
        }