import numpy as np

def dot_product(x: list, y: list) -> float:
    x = np.asarray(x, dtype = float)
    y = np.asarray(y, dtype = float)

    result = 0.0
    for xi,yi in zip(x,y):
        result = result + (xi*yi)
    return result
  