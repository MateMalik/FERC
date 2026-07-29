import numpy as np


def run_fcm(X, k, m=2.0, max_iter=100):
    n, d = X.shape
    U = np.random.dirichlet(np.ones(k), size=n)

    for it in range(max_iter):
        Um = U ** m
        C = (Um.T @ X) / np.sum(Um, axis=0)[:, None]

        dist = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
        dist = np.fmax(dist, 1e-9)
        U_new = 1 / dist
        U_new = U_new / np.sum(U_new, axis=1, keepdims=True)

        if np.linalg.norm(U_new - U) < 1e-5:
            break
        U = U_new

    labels = np.argmax(U, axis=1)
    return labels, C, it + 1, None
