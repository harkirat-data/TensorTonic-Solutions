import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    
    x = np.asarray(x, dtype = float)

    pmf = np.where(x == 0, 1-p, p)

    mean = float(p)
    var = p * (1 - p)

    return {
        'pmf': pmf,
        'mean':mean,
        'variance':var
    }
        