import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    X = np.asarray(X, dtype = float)
    n = len(X)
    mean = np.mean(X, axis = 0)
    centered_data = X - mean
    Covariance_matrix = 1/(n-1) * centered_data.T @ centered_data
    eigenvalues, eigenvectors = np.linalg.eigh(Covariance_matrix)
    idx = np.argsort(eigenvalues)[::-1]
    top_k_vectors = eigenvectors[:, idx[:k]]
    X_projected = centered_data @ top_k_vectors
    

    return X_projected
    