import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def get_optimal_p_q(df, metric):
    # --- LEFT PANEL: KMeans & FCM ---
    df_ferc_best_params = df[df[metric] == df[metric].max()]
    df_ferc_opt = df[(df["q"] == df_ferc_best_params["q"].max()) & (df["p"] == df_ferc_best_params["p"].max())]
    return df_ferc_opt.p.max(), df_ferc_opt.q.max()

def plot_clusters_2d(X, labels, centers=None, title=""):
    plt.figure(figsize=(7, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=20)
    if centers is not None:
        plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=120)
    plt.title(title)
    plt.grid(True)
    plt.show()


def plot_3d_center_shift_separate(q_list, p_list, shift_dict):

    Q, P = np.meshgrid(q_list, p_list, indexing="ij")

    # Colors:  green → low values, red → high
    cmap_name = "RdYlGn_r"

    for tnorm_name, shift_matrix in shift_dict.items():

        fig = plt.figure(figsize=(16, 10))
        ax = fig.add_subplot(111, projection="3d")

        # values normalization Δ
        cmap = plt.get_cmap(cmap_name)
        norm = plt.Normalize(vmin=np.min(shift_matrix[f'sim_{0}']), vmax=np.max(shift_matrix[f'sim_{0}']))
        facecolors = cmap(norm(shift_matrix[f'sim_{0}']))

        # --- surface ---
        ax.plot_surface(
            Q, P, shift_matrix[f'sim_{0}'],
            facecolors=facecolors,
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=True,
            shade=True,
            alpha=0.95
        )

        ax.set_title(f"Center shift Δ(q,p) — {tnorm_name} t-norm")
        ax.set_xlabel("q (fuzzifier)")
        ax.set_ylabel("p (attribute weight)")
        ax.set_zlabel("center shift")

        plt.tight_layout()
        plt.show()

def plot_accuracy(df, k):

    fig, ax = plt.subplots(1, 2, figsize=(16, 10))

    # --- LEFT PANEL: KMeans & FCM ---

    p, q = get_optimal_p_q(df, "ferc_mean_acc")
    df_ferc_opt = df[(df["p"] == p) & (df["q"] == q)]

    ax[0].plot(df_ferc_opt["iter"], df_ferc_opt["km_mean_acc"], "-", label="KMeans")
    ax[0].plot(df_ferc_opt["iter"], df_ferc_opt["fcm_mean_acc"], "-", label="FCM")
    ax[0].plot(df_ferc_opt["iter"], df_ferc_opt["ferc_mean_acc"], "-", label="FERC")
    ax[0].set_xticks(df_ferc_opt["iter"])

    ax[0].set_xlabel("Simulation")
    ax[0].set_ylabel("Mean accuracy")
    ax[0].set_title(f"Accuracy comparison (clusters = {k}, q={q})")
    ax[0].grid(True)
    ax[0].legend()

    # --- RIGHT PANEL: FERC for all q,p combinations ---
    df_ferc_opt = df[(df["q"] == q)]
    for (q, p), df_qp in df_ferc_opt.groupby(["q", "p"]):
        ax[1].plot(df_qp["iter"], df_qp["ferc_mean_acc"], "-o",
                   label=f"FERC q={q}, p={p}")

    ax[1].set_xlabel("Simulation")
    ax[1].set_ylabel("Mean accuracy")
    ax[1].set_xticks(df_ferc_opt["iter"])
    ax[1].set_title(f"Accuracy: FERC for all q,p (k={k})")
    ax[1].grid(True)
    ax[1].legend()

    plt.tight_layout()
    plt.show()


def plot_iterations(df, k):

    p, q = get_optimal_p_q(df, "ferc_mean_iter")
    df_ferc_opt = df[(df["p"] == p) & (df["q"] == q)]

    plt.figure(figsize=(7, 5))
    plt.plot(df_ferc_opt["iter"], df_ferc_opt["km_mean_iter"], "-", label="KMeans")
    plt.plot(df_ferc_opt["iter"], df_ferc_opt["fcm_mean_iter"], "-", label="FCM")
    plt.plot(df_ferc_opt["iter"], df_ferc_opt["ferc_mean_iter"], "-", label="FERC")
    plt.xticks(df_ferc_opt["iter"])
    plt.xlabel("Simulation")
    plt.ylabel("Mean iterations")
    plt.title(f"Iterations comparison (clusters={k}, q={q})")
    plt.grid(True)
    plt.legend()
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

    plt.figure(figsize=(16, 10))

    # --- True labels ---
    plt.subplot(2, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=y_true, cmap="tab10", s=20)
    plt.title(f"True labels")
    plt.grid(True)

    # --- KMeans ---
    plt.subplot(2, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=km_labels, cmap="tab10", s=20)
    plt.scatter(km_centers[:, 0], km_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.title(f"KMeans")
    plt.grid(True)

    # --- FCM ---
    plt.subplot(2, 2, 3)
    plt.scatter(X[:, 0], X[:, 1], c=fcm_labels, cmap="tab10", s=20)
    plt.scatter(fcm_centers[:, 0], fcm_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.title(f"Fuzzy C-Means {title_suffix}")
    plt.grid(True)

    # --- FERC ---
    plt.subplot(2, 2, 4)
    plt.scatter(X[:, 0], X[:, 1], c=ferc_labels, cmap="tab10", s=20)
    plt.scatter(ferc_centers[:, 0], ferc_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.title(f"FERC-FCM {title_suffix}")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def plot_mixing_heatmap(M_matrix, title="Cluster mixing coefficient M(i,j)"):

    k = M_matrix.shape[0]

    plt.figure(figsize=(16, 10))
    plt.imshow(M_matrix, cmap="viridis", origin="lower")

    plt.colorbar(label="Mixing coefficient M")

    plt.xticks(ticks=np.arange(k), labels=[f"c{j}" for j in range(k)])
    plt.yticks(ticks=np.arange(k), labels=[f"c{i}" for i in range(k)])

    plt.xlabel("Cluster j")
    plt.ylabel("Cluster i")
    plt.title(title)

    # values labels
    for i in range(k):
        for j in range(k):
            plt.text(j, i, f"{M_matrix[i, j]:.2f}",
                     ha="center", va="center", color="white", fontsize=10)

    plt.tight_layout()
    plt.show()


def plot_delta_heatmaps(shift_dict, q_list, p_list):

    for tnorm_name, shift_matrix in shift_dict.items():

        plt.figure(figsize=(8, 6))

        # green = low values, red = high
        plt.imshow(
            shift_matrix[f'sim_{0}'],
            cmap="RdYlGn_r",     # green → yellow → red
            origin="lower",
            aspect="auto"
        )

        plt.colorbar(label="Center shift Δ")

        plt.xticks(
            ticks=np.arange(len(p_list)),
            labels=[f"{p:.2f}" for p in p_list]
        )
        plt.yticks(
            ticks=np.arange(len(q_list)),
            labels=[f"{q:.2f}" for q in q_list]
        )

        plt.xlabel("p (attribute weight)")
        plt.ylabel("q (fuzzifier)")
        plt.title(f"Δ(q,p) heatmap — {tnorm_name} t-norm")

        # labels in cells
        for i in range(len(q_list)):
            for j in range(len(p_list)):
                plt.text(
                    j, i,
                    f"{shift_matrix[f'sim_{0}'][i, j]:.3f}",
                    ha="center", va="center",
                    color="black", fontsize=9
                )

        plt.tight_layout()
        plt.show()