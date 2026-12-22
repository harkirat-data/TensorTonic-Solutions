import numpy as np

def positional_encoding(seq_len, d_model, base=10000.0):

    pe = np.zeros((seq_len, d_model))

    pos = np.arange(seq_len)
    i = np.arange(0, d_model, 2)

    denominator = base ** ( i / d_model)

    pe[:, 0::2] = np.sin(pos[:, None] / denominator)

    pe[:, 1::2] = np.cos(pos[:, None] / denominator[:d_model//2])

    return pe