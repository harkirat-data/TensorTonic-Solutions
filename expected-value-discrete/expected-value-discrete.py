import numpy as np

def expected_value_discrete(x: list, p: list) -> float:

    arr = zip(x,p)
    result = 0
    for xi, pi in arr:
        result += (xi * pi)
    return result
    pass