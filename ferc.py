import numpy as np
import time

def tnorm_product(a, b): return a * b
def tnorm_godel(a, b): return np.minimum(a, b)
def tnorm_lukasiewicz(a, b): return np.maximum(0.0, a + b - 1.0)
def tnorm_hamacher(a, b): return (a * b) / (a + b - a * b + 1e-12)

TNORMS = {
    "product": tnorm_product,
    "godel": tnorm_godel,
    "lukasiewicz": tnorm_lukasiewicz,
    "hamacher": tnorm_hamacher,
}


def fer_equivalence(X, C, p_attr, tnorm_name="product"):
    """
    Vectorized fuzzy equivalence E(x,c) for all points and centers.
    X: (n, d), C: (k, d), p_attr: (d,)
    Returns E: (n, k)
    """
    tnorm = TNORMS[tnorm_name]

    diff = np.abs(X[:, None, :] - C[None, :, :])     # (n, k, d)


    # --- similarity depending on t-norm ---
    if tnorm_name == "product":
        # multiplicative decay
        sims = 1.0 / (1.0 + diff * p_attr[None, None, :])

    elif tnorm_name == "godel":
        # Gödel similarity: 1 - normalized distance
        sims = 1.0 - np.minimum(1.0, diff * p_attr[None, None, :])

    elif tnorm_name == "lukasiewicz":
        # linear similarity: max(0, 1 - p*diff)
        sims = np.maximum(0.0, 1.0 - diff * p_attr[None, None, :])

    elif tnorm_name == "hamacher":
        # harmonic similarity: 1 / (1 + p*diff)
        sims = 1.0 / (1.0 + diff * p_attr[None, None, :])

    else:
        raise ValueError(f"Unknown t-norm: {tnorm_name}")

    # --- aggregate attribute similarities using the t-norm ---
    e = sims[..., 0]
    for idx in range(1, sims.shape[2]):
        e = tnorm(e, sims[..., idx])

    return e

def run_ferc(
    X,
    k=2,
    q=2.0,
    p_attr=None,
    tnorm_name="product",
    max_iter=100,
    eps=1e-5,
    random_state=42,
):
    np.random.seed(random_state)
    n, d = X.shape

    if p_attr is None:
        p_attr = np.ones(d)
    p_attr = np.asarray(p_attr)

    # centres initialization
    C = X[np.random.choice(n, k, replace=False)]

    # membership initialization
    u = np.random.rand(n, k)
    u /= u.sum(axis=1, keepdims=True)

    SSE_history = []

    for it in range(max_iter):
        u_old = u.copy()

        # equiavalence
        E = fer_equivalence(X, C, p_attr, tnorm_name)

        D = -np.log(E + 1e-12)
        D = np.clip(D, 1e-12, None)

        # membership update
        power = -1.0 / (q - 1.0)
        D_power = D ** power

        u = D_power / D_power.sum(axis=1, keepdims=True)

        # centers update
        u_q = u ** q
        for j in range(k):
            C[j] = (u_q[:, j][:, None] * X).sum(axis=0) / (u_q[:, j].sum() + 1e-12)

        # SSE
        SSE = np.sum(u_q * np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2))
        SSE_history.append(SSE)

        # stop criteria
        if it > 1:
            rel_err = (SSE_history[-2] - SSE_history[-1]) / (SSE_history[-1] + 1e-12)
            if abs(rel_err) < eps:
                break

    labels = np.argmax(u, axis=1)
    return labels, it + 1, SSE_history, C
