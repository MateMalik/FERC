import numpy as np

def generate_data(mus, sigmas, nsamples):
    X_list = []
    y_list = []

    for idx, (mu, sigma, n) in enumerate(zip(mus, sigmas, nsamples)):
        Xc = np.random.normal(loc=mu, scale=sigma, size=(n, mus.shape[1]))
        Xc = np.clip(Xc, 0.0, 1.0)
        X_list.append(Xc)
        y_list.append(np.full(n, idx))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y
