import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    x = np.asarray(x,dtype = float)
    mean = np.mean(x)
    rng = np.random.default_rng(seed)
    bootstrap_mean = []
    for b in range(n_bootstrap):
        bootstrap_sample = rng.choice(x, size = len(x), replace=True )
        sample_mean = np.mean(bootstrap_sample)
        bootstrap_mean.append(sample_mean)

    alpha = (1 - ci)/ 2
    
    lower = np.percentile(bootstrap_mean, alpha*100)
    upper = np.percentile(bootstrap_mean, (1-alpha)*100)

    return {
    'bootstrap_mean': float(np.mean(bootstrap_mean)),
    'lower': float(lower),
    'upper': float(upper)
}
