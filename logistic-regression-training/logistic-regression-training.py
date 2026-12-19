import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    n_features = X.shape[1]
    w = np.zeros(n_features)
    b = 0.0
    def forward(X):
        z = X @ w + b
        p = _sigmoid(z)
        
        return p
        
    def gradients():

        p = forward(X)
        w_grad = (X.T @ (p-y)) / len(y)
        b_grad = np.mean(p-y)
        
        return w_grad, b_grad
        
    def update():
        
        nonlocal w, b
        w_grad,b_grad = gradients()        
        
        w = w - lr * w_grad
        b = b - lr * b_grad
        
        return w,b

    for epoch in range(steps):
        update()

    return w, float(b)

        
pass