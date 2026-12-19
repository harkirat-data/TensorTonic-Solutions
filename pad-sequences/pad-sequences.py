import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """

    N = len(seqs)
    if max_len is not None:
        L = max_len
    else:
        L = max((len(seq) for seq in seqs), default = 0)

    result = np.full((N,L), pad_value)

    for i, seq in enumerate(seqs):
        copy_len = min(len(seq), L)
        result[i,:copy_len] = seq[:copy_len]
    return result