import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train_logistic_regression(X,y, lr = 0.1 , steps = 1000):
    X = np.asarray(X)
    y = np.asarray(y)

    A,B = X.shape
    w = np.zeros(B)
    b = 0.0

    for epochs in range(steps):

        #forward prop
        p = sigmoid(X @ w + b)

        #gradients
        error = p - y

        grad_w = X.T @ error/ A
        grad_b = np.sum(error)/ A 

        #update

        w -= lr * grad_w
        b -= lr * grad_b

    return w, b