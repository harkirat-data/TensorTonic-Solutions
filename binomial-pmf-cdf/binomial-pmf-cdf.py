import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    p = np.asarray(p, dtype = float)

    pmf = math.comb(n,k) * p**k * (1-p)**(n-k)
    cdf = sum(math.comb(n,i) * p**i * (1-p)**(n-i) for i in range(k+1))

    return {
        'pmf': pmf,
        'cdf': cdf
    }
    
    