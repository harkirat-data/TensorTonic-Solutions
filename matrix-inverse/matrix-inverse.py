import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:

    A = np.asarray(A, dtype=float)

    n = A.shape[0]

    I = np.eye(n)

    aug = np.hstack((A, I))

    for col in range(n):

        # Find pivot row
        pivot = col + np.argmax(np.abs(aug[col:, col]))

        # Check for singular matrix
        if np.isclose(aug[pivot, col], 0):
            return None

        # Swap rows
        aug[[col, pivot]] = aug[[pivot, col]]

        # Normalize pivot row
        aug[col] = aug[col] / aug[col, col]

        # Eliminate other rows
        for row in range(n):
            if row != col:
                factor = aug[row, col]
                aug[row] = aug[row] - factor * aug[col]

    return aug[:, n:]