from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:

    n = len(x)
    x = np.asarray(x, dtype = float)
    mean = np.sum(x)/n

    sorted_x = np.sort(x)
    if n % 2 == 0:
        median = (sorted_x[n//2 -1] + sorted_x[n//2]) / 2
    else:
        median = sorted_x[n//2]
    count = Counter(sorted_x)
    mode = count.most_common(1)[0][0]

    return {
        "mean": float(mean),
        "median": float(median),
        "mode": float(mode)
    }
    
