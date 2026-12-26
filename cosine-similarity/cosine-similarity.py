import numpy as np

def cosine_similarity(a: list, b: list) -> float:

    a = np.asarray(a, dtype = float)
    b = np.asarray(b, dtype = float)

    dot = np.dot(a,b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0: return 0.0
    result = dot / denominator

    return result