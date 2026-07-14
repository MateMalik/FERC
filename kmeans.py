import numpy as np

def run_kmeans(X, k, max_iter=100, tol=1e-5, random_state=None):
    """
    Быстрый векторизованный KMeans.
    X: (n, d)
    k: число кластеров
    Возвращает: labels, centers, n_iter, inertia
    """

    if random_state is not None:
        np.random.seed(random_state)

    n, d = X.shape

    # --- инициализация центров: случайные точки ---
    idx = np.random.choice(n, k, replace=False)
    centers = X[idx].copy()

    labels = np.zeros(n, dtype=int)
    inertia = None

    for it in range(max_iter):
        centers_old = centers.copy()

        # --- расстояния: полностью векторизовано ---
        # dist[i, j] = ||X[i] - centers[j]||_2
        diff = X[:, None, :] - centers[None, :, :]      # (n, k, d)
        dist = np.sum(diff**2, axis=2)                  # (n, k) — квадрат расстояния

        # --- присвоение меток ---
        labels = np.argmin(dist, axis=1)

        # --- пересчёт центров ---
        for j in range(k):
            mask = (labels == j)
            if np.any(mask):
                centers[j] = X[mask].mean(axis=0)
            # если кластер пустой — оставляем центр как есть

        # --- проверка сходимости ---
        shift = np.linalg.norm(centers - centers_old)
        if shift < tol:
            break

    # --- inertia (сумма квадратов расстояний до центров) ---
    diff = X[:, None, :] - centers[None, :, :]
    dist = np.sum(diff**2, axis=2)
    inertia = np.sum(np.min(dist, axis=1))

    return labels, centers, it + 1, inertia
