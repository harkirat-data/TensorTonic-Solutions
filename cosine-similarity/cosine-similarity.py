import numpy as np

def cosine_similarity(a: list, b: list) -> float:

    a = np.asarray(a, dtype = float)
    b = np.asarray(b, dtype = float)

    dot = sum(x*y for x,y in zip(a,b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(y*y for y in b))
    
    result = float(dot/(norm_a*norm_b)) if norm_a and norm_b else 0.0

    return result