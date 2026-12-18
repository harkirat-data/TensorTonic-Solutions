import numpy as np

def sigmoid(x):
    x = np.asarray(x, dtype = float)
    
    negexp = np.exp(-x)
    result = (1 / (1 + negexp))

    if result.ndim == 0:
        return float(result)

    return result

