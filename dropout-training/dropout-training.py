import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x = np.asarray(x, dtype = float)
    random_value = rng.random(x.shape) if rng is not None else np.random(x.shape)

    mask = (random_value < (1-p)).astype(float) / (1-p)
    output = (x*mask)

    return output, mask

    
    pass