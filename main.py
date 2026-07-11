import os

from matplotlib.pyplot import subplots

os.environ["OMP_NUM_THREADS"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import time

from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from scipy.optimize import linear_sum_assignment

from mpl_toolkits.mplot3d import Axes3D


q_list = [1.75, 2.0, 2.25]
p_list = [0.0, 0.2, 0.5, 0.8, 1.0]

def plot_3d_center_shift_all_tnorms(q_list, p_list, shift_dict):
    """
    q_list: список q
    p_list: список p
    shift_dict: словарь вида:
        {
            "product": shift_matrix_product,
            "godel": shift_matrix_godel,
            "lukasiewicz": shift_matrix_lukasiewicz,
            "hamacher": shift_matrix_hamacher
        }
    где каждая матрица имеет размер len(q_list) × len(p_list)
    """

    Q, P = np.meshgrid(q_list, p_list, indexing="ij")

    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Цветовые карты для поверхностей
    cmap_dict = {
        "product": "viridis",
        "godel": "plasma",
        "lukasiewicz": "cividis",
        "hamacher": "inferno"
    }

    # Цвета для легенды (не обязательно совпадают с colormap)
    legend_colors = {
        "product": "green",
        "godel": "purple",
        "lukasiewicz": "orange",
        "hamacher": "red"
    }

    for tnorm_name, shift_matrix in shift_dict.items():
        ax.plot_surface(
            Q, P, shift_matrix,
            cmap=cmap_dict[tnorm_name],
            alpha=0.7,
            edgecolor="none"
        )

    # Создаём легенду вручную
    legend_elements = [
        Line2D([0], [0], marker='o', color='w',
               label=f"{tnorm_name} t-norm",
               markerfacecolor=legend_colors[tnorm_name],
               markersize=10)
        for tnorm_name in shift_dict.keys()
    ]

    ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(1.05, 1))

    # --- ДИНАМИЧЕСКОЕ ОПИСАНИЕ ПАРАМЕТРОВ ---
    q_str = ", ".join([str(q) for q in q_list])
    p_str = ", ".join([str(p) for p in p_list])
    tnorm_str = ", ".join(shift_dict.keys())

    ax.set_title(
        f"Center shift Δ(q, p) for t-norms: {tnorm_str}\n"
        f"q values: {q_str}\n"
        f"p values: {p_str}",
        pad=20
    )

    ax.set_xlabel("q (fuzzifier)")
    ax.set_ylabel("p (attribute weight)")
    ax.set_zlabel("Center shift Δ")
    ax.set_title("Center shift Δ(q, p) for all t-norms")

    plt.tight_layout()
    plt.show()

def plot_final_comparison_with_centers(
    X,
    y_true,
    km_labels,
    km_centers,
    fcm_labels,
    fcm_centers,
    ferc_labels,
    ferc_centers,
    title_suffix=""
):
    """
    Отображает:
    1) Истинные метки
    2) KMeans + центры
    3) FCM + центры
    4) FERC-FCM + центры
    """

    plt.figure(figsize=(16, 10))

    # --- True labels ---
    plt.subplot(2, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=y_true, cmap="tab10", s=20)
    plt.title(f"True labels {title_suffix}")
    plt.grid(True)

    # --- KMeans ---
    plt.subplot(2, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=km_labels, cmap="tab10", s=20)
    plt.scatter(km_centers[:, 0], km_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.title(f"KMeans {title_suffix}")
    plt.grid(True)

    # --- FCM ---
    plt.subplot(2, 2, 3)
    plt.scatter(X[:, 0], X[:, 1], c=fcm_labels, cmap="tab10", s=20)
    plt.scatter(fcm_centers[:, 0], fcm_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.title(f"Fuzzy C-Means {title_suffix}")
    plt.grid(True)

    # --- FERC-FCM ---
    plt.subplot(2, 2, 4)
    plt.scatter(X[:, 0], X[:, 1], c=ferc_labels, cmap="tab10", s=20)
    plt.scatter(ferc_centers[:, 0], ferc_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.title(f"FERC-FCM {title_suffix}")
    plt.grid(True)

    plt.tight_layout()
    plt.show()



# ============================================================
# 1. Генерация данных
# ============================================================

def generate_data(mu_list, sigma_list, n_points_list):
    """
    Генерация k кластеров в n-мерном кубе [0,1]^n.
    mu_list: список центров кластеров (shape: k × n)
    sigma_list: список стандартных отклонений (shape: k × n)
    n_points_list: количество точек в каждом кластере
    """
    k = len(mu_list)
    n = len(mu_list[0])
    X = []
    y = []

    for cluster_id in range(k):
        mu = mu_list[cluster_id]
        sigma = sigma_list[cluster_id]
        n_points = n_points_list[cluster_id]

        pts = []
        # перегенерация точек вне [0,1]^n
        while len(pts) < n_points:
            x = np.random.normal(mu, sigma)
            if np.all((0 <= x) & (x <= 1)):
                pts.append(x)

        X.append(np.array(pts))
        y.append(np.full(n_points, cluster_id))

    return np.vstack(X), np.concatenate(y)


# ============================================================
# 2. Коэффициент смешанности
# ============================================================

def mixing_coefficient(mu1, mu2, sigma1, sigma2):
    """
    M = d(c1, c2) / (sigma1 + sigma2)
    Для обобщения на n измерений используется евклидово расстояние.
    """
    d = np.linalg.norm(mu1 - mu2)
    return d / (np.linalg.norm(sigma1) + np.linalg.norm(sigma2))


# ============================================================
# 3. Accuracy через Hungarian algorithm
# ============================================================

def hungarian_accuracy(y_true, y_pred, k):
    """
    Корректная accuracy с учётом перестановки меток.
    """
    cost = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            cost[i, j] = np.sum((y_true == i) & (y_pred == j))

    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = {col_ind[j]: row_ind[j] for j in range(k)}
    y_mapped = np.array([mapping[l] for l in y_pred])

    return accuracy_score(y_true, y_mapped)


# ============================================================
# 4. KMeans
# ============================================================

def run_kmeans(X, k):
    """
    Запуск KMeans и сбор метрик.
    """
    t0 = time.time()
    km = KMeans(n_clusters=k, n_init=10)
    km_labels = km.fit_predict(X)
    km_centers = km.cluster_centers_
    runtime = time.time() - t0
    return km_labels, km_centers, km.n_iter_, runtime


# ============================================================
# 5. Fuzzy C-Means (scikit-fuzzy или fallback)
# ============================================================

try:
    import skfuzzy as fuzz
    SKFUZZ_AVAILABLE = True
except ImportError:
    SKFUZZ_AVAILABLE = False


def run_fcm(X, k, m=2.0, max_iter=100, eps=1e-5):
    """
    Запуск Fuzzy C-Means.
    Если scikit-fuzzy доступен — используем его.
    Иначе fallback-реализация.
    """
    if SKFUZZ_AVAILABLE:
        t0 = time.time()
        cntr, u, _, _, _, _, n_iter = fuzz.cluster.cmeans(
            X.T, c=k, m=m, error=eps, maxiter=max_iter, init=None
        )
        runtime = time.time() - t0
        labels = np.argmax(u, axis=0)
        return labels, n_iter, runtime

    # fallback-реализация
    N, d = X.shape
    U = np.random.rand(N, k)
    U /= U.sum(axis=1, keepdims=True)

    t0 = time.time()
    for it in range(max_iter):
        U_old = U.copy()

        um = U ** m
        centers = (um.T @ X) / um.sum(axis=0)[:, None]

        dist = np.zeros((N, k))
        for j in range(k):
            dist[:, j] = np.linalg.norm(X - centers[j], axis=1) + 1e-12

        for i in range(N):
            for j in range(k):
                denom = np.sum((dist[i, j] / dist[i, :]) ** (2/(m-1)))
                U[i, j] = 1.0 / denom

        if np.linalg.norm(U - U_old) < eps:
            break

    runtime = time.time() - t0
    labels = np.argmax(U, axis=1)
    return labels, centers, it+1, runtime


# ============================================================
# 6. FERC — Fuzzy Equivalence Relation Clustering
# ============================================================



# t-нормы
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
    Векторизованная эквивалентность E(x,c) для всех точек и центров.
    X: (n, d), C: (k, d), p_attr: (d,)
    Возвращает E: (n, k)
    """
    tnorm = TNORMS[tnorm_name]

    diff = np.abs(X[:, None, :] - C[None, :, :])     # (n, k, d)
    sims = np.exp(-diff * p_attr[None, None, :])     # (n, k, d)

    e = sims[..., 0]
    for idx in range(1, sims.shape[2]):
        e = tnorm(e, sims[..., idx])

    return e


def run_ferc_fcm(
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

    # инициализация центров
    C = X[np.random.choice(n, k, replace=False)]

    # инициализация принадлежностей
    u = np.random.rand(n, k)
    u /= u.sum(axis=1, keepdims=True)

    SSE_history = []
    t0 = time.time()

    for it in range(max_iter):
        u_old = u.copy()

        # эквивалентность и диссимиляция
        E = fer_equivalence(X, C, p_attr, tnorm_name)
        D = -np.log(E + 1e-12)
        D = np.clip(D, 1e-12, None)

        # обновление принадлежностей
        power = -1.0 / (q - 1.0)
        D_power = D ** power
        u = D_power / D_power.sum(axis=1, keepdims=True)

        # обновление центров
        u_q = u ** q
        for j in range(k):
            C[j] = (u_q[:, j][:, None] * X).sum(axis=0) / (u_q[:, j].sum() + 1e-12)

        # SSE
        SSE = np.sum(u_q * np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2))
        SSE_history.append(SSE)

        # критерий остановки
        if it > 1:
            rel_err = (SSE_history[-2] - SSE_history[-1]) / (SSE_history[-1] + 1e-12)
            if abs(rel_err) < eps:
                break

    runtime = time.time() - t0
    labels = np.argmax(u, axis=1)
    return labels, it + 1, SSE_history, runtime, C




# ============================================================
# 7. Серия экспериментов
# ============================================================

def run_experiments(distances, n_runs=10, tnorm="product"):
    results = []



    shift_dict = {
        "product": np.zeros((len(q_list), len(p_list))),
        "godel": np.zeros((len(q_list), len(p_list))),
        "lukasiewicz": np.zeros((len(q_list), len(p_list))),
        "hamacher": np.zeros((len(q_list), len(p_list))),
    }

    shift_matrix = np.zeros((len(q_list), len(p_list)))

    sigma1 = np.array([0.05, 0.05])
    sigma2 = np.array([0.05, 0.05])

    for d in distances:
        mu1 = np.array([0.3, 0.5])
        mu2 = np.array([0.3 + d, 0.5])

        M = mixing_coefficient(mu1, mu2, sigma1, sigma2)

        for qi_idx, q in enumerate(q_list):
            for pi_idx, p_val in enumerate(p_list):

                p_attr = np.array([p_val, 1 - p_val])

                km_accs, fcm_accs, ferc_accs = [], [], []
                km_iters, fcm_iters, ferc_iters = [], [], []
                km_times, fcm_times, ferc_times = [], [], []

                example_run = None

                for _ in range(n_runs):
                    X, y_true = generate_data([mu1, mu2], [sigma1, sigma2], [300, 300])
                    example_run = (X, y_true)

                    # KMeans
                    km_labels, km_centers, km_iter, km_time = run_kmeans(X, k=2)
                    km_acc = hungarian_accuracy(y_true, km_labels, k=2)

                    km_accs.append(km_acc)
                    km_iters.append(km_iter)
                    km_times.append(km_time)

                    # FCM
                    fcm_labels, fcm_centers, fcm_iter, fcm_time = run_fcm(X, k=2)
                    fcm_acc = hungarian_accuracy(y_true, fcm_labels, k=2)

                    fcm_accs.append(fcm_acc)
                    fcm_iters.append(fcm_iter)
                    fcm_times.append(fcm_time)

                    # FERC-FCM
                    for tnorm_name in ["product", "godel", "lukasiewicz", "hamacher"]:
                        ferc_labels, ferc_iter, ferc_SSE, ferc_time, ferc_centers = run_ferc_fcm(
                            X,
                            k=2,
                            q=q,
                            p_attr=p_attr,
                            tnorm_name=tnorm_name,
                        )

                        ferc_acc = hungarian_accuracy(y_true, ferc_labels, k=2)

                        ferc_accs.append(ferc_acc)
                        ferc_iters.append(ferc_iter)
                        ferc_times.append(ferc_time)

                        true_centers = np.array([mu1, mu2])

                        center_shift = np.mean(np.linalg.norm(ferc_centers - true_centers, axis=1))
                        shift_dict[tnorm_name][qi_idx, pi_idx] = center_shift


                    # plot_final_comparison_with_centers(
                    #     X,
                    #     y_true,
                    #     km_labels,
                    #     km_centers,
                    #     fcm_labels,
                    #     fcm_centers,
                    #     ferc_labels,
                    #     ferc_centers,
                    #     title_suffix=f"(q={q}, p={p_attr}, tnorm={tnorm}, dist={d: .4f})"
                    # )



                results.append({
                    "M": M,
                    "q": q,
                    "p": p_val,

                    "km_mean_acc": np.mean(km_accs),
                    "km_mean_iter": np.mean(km_iters),
                    "km_mean_time": np.mean(km_times),

                    "fcm_mean_acc": np.mean(fcm_accs),
                    "fcm_mean_iter": np.mean(fcm_iters),
                    "fcm_mean_time": np.mean(fcm_times),

                    "ferc_mean_acc": np.mean(ferc_accs),
                    "ferc_mean_iter": np.mean(ferc_iters),
                    "ferc_mean_time": np.mean(ferc_times),

                    "example": example_run,
                })

    return pd.DataFrame(results), shift_dict


# ============================================================
# 8. Графики
# ============================================================

def plot_accuracy(df):
    fig, ax = plt.subplots(1, 2, figsize=(16, 10))

    # --- ЛЕВАЯ ПАНЕЛЬ ---
    ax[0].plot(df["M"], df["km_mean_acc"], "-o", label="KMeans")
    ax[0].plot(df["M"], df["fcm_mean_acc"], "-o", label="FCM")

    # FERC для конкретных q=2, p=0.5
    df_sel = df[(df.q == 2.0) & (df.p == 0.5)]
    ax[0].plot(df_sel["M"], df_sel["ferc_mean_acc"], "-o",
               label="FERC, q=2.0, p=0.5")

    ax[0].set_xlabel("Mixing coefficient M")
    ax[0].set_ylabel("Mean accuracy")
    ax[0].set_title("Accuracy: KMeans, FCM, FERC (selected q,p)")
    ax[0].grid(True)
    ax[0].legend()

    # --- ПРАВАЯ ПАНЕЛЬ ---
    for q in q_list:
        for p_val in p_list:
            df_qp = df[(df.q == q) & (df.p == p_val)]
            ax[1].plot(df_qp["M"], df_qp["ferc_mean_acc"], "-o",
                       label=f"FERC q={q}, p={p_val}")

    ax[1].set_xlabel("Mixing coefficient M")
    ax[1].set_ylabel("Mean accuracy")
    ax[1].set_title("Accuracy: FERC for all q,p combinations")
    ax[1].grid(True)
    ax[1].legend()

    plt.tight_layout()
    plt.show()


def plot_iterations(df):
    for p in p_list:
        df_p = df[df["p"] == p]
        grouped = df_p.groupby(["M"], as_index=False).mean(numeric_only=True)

        plt.figure(figsize=(16,10))
        plt.plot(grouped["M"], grouped["km_mean_iter"], "-o", label="KMeans iterations")
        plt.plot(grouped["M"], grouped["fcm_mean_iter"], "-o", label="FCM iterations")
        plt.plot(grouped["M"], grouped["ferc_mean_iter"], "-o", label=f"FERC p={p}")
        plt.xlabel("Mixing coefficient M")
        plt.ylabel("Mean iterations")
        plt.grid(True)
        plt.legend()
        plt.show()


def plot_scatter_example(example):

    X, y_true = example
    plt.figure(figsize=(5,5))
    plt.scatter(X[:,0], X[:,1], c=y_true, cmap="tab10", s=20)
    plt.title("True labels")
    plt.grid(True)
    plt.show()


# ============================================================
# 9. Запуск
# ============================================================

if __name__ == "__main__":
    distances = np.linspace(0.05, 0.8, 10)
    df, shift_dict = run_experiments(distances, n_runs=1)
    plot_3d_center_shift_all_tnorms(q_list, p_list, shift_dict)

    plot_accuracy(df)
    plot_iterations(df)

