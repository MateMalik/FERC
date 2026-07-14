import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns

def get_optimal_p_q(df, metric):
    # --- LEFT PANEL: KMeans & FCM ---
    df_ferc_best_params = df[df[metric] == df[metric].max()]
    df_ferc_opt = df[(df["q"] == df_ferc_best_params["q"].max()) & (df["p"] == df_ferc_best_params["p"].max())]
    return df_ferc_opt.p.max(), df_ferc_opt.q.max()

def plot_3d_center_shift_separate(q_list, p_list, shift_dict, save_dir=None):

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
        if save_dir:
            plt.savefig(os.path.join(save_dir, f"center_shift_{tnorm_name}.png"), dpi=300)
        plt.close()

def plot_accuracy(df, k, save_dir=None):

    plt.figure(figsize=(7, 5))

    # --- LEFT PANEL: KMeans & FCM ---

    p, q = get_optimal_p_q(df, "ferc_mean_acc")
    df_ferc_opt = df[(df["p"] == p) & (df["q"] == q)]

    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["km_mean_acc"], "-", label="KMeans")
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["fcm_mean_acc"], "-", label="FCM")
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["ferc_mean_acc"], "-", label="FERC")


    plt.xlabel("Simulation")
    plt.ylabel("Mean accuracy")
    plt.ylim(0, 1.1)
    plt.title(f"Accuracy comparison (clusters={k}, q={q})")
    plt.title(f"Accuracy comparison (clusters = {k}, q={q})")
    plt.grid(True)
    plt.legend()

    unique_run_id = sorted(df_ferc_opt["run_id"].unique())
    step = max(1, len(unique_run_id) // 5)  # show ~15 ticks max
    plt.xticks(unique_run_id[::step], rotation=45)

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "accuracy.png"), dpi=300)
    plt.close()


def plot_iterations(df, k, save_dir=None):

    p, q = get_optimal_p_q(df, "ferc_mean_iter")
    df_ferc_opt = df[(df["p"] == p) & (df["q"] == q)]

    plt.figure(figsize=(7, 5))
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["km_mean_iter"], "-", label="KMeans")
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["fcm_mean_iter"], "-", label="FCM")
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["ferc_mean_iter"], "-", label="FERC")

    plt.xlabel("Simulation")
    plt.ylabel("Mean iterations")
    plt.title(f"Iterations comparison (clusters={k}, q={q})")
    plt.grid(True)
    plt.legend()

    unique_run_id = sorted(df_ferc_opt["run_id"].unique())
    step = max(1, len(unique_run_id) // 5)  # show ~15 ticks max
    plt.xticks(unique_run_id[::step], rotation=45)


    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "iterations.png"), dpi=300)
    plt.close()


def plot_final_comparison_with_centers(
    X,
    y_true,
    km_labels,
    km_centers,
    fcm_labels,
    fcm_centers,
    ferc_labels,
    ferc_centers,
    title_suffix="",
    save_dir=None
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
    plt.title(f"FERC {title_suffix}")
    plt.grid(True)

    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir, dpi=300)
    plt.close()

def plot_mixing_heatmap(M_matrix, title="Cluster mixing coefficient M(i,j)", save_dir=None):

    k = M_matrix.shape[0]

    plt.figure(figsize=(16, 10))
    plt.imshow(M_matrix, cmap="viridis", origin="lower")

    plt.colorbar(label="Mixing coefficient M")

    plt.xticks(ticks=np.arange(k), labels=[f"c{j}" for j in range(k)])
    plt.yticks(ticks=np.arange(k), labels=[f"c{i}" for i in range(k)])

    plt.xlabel("Clusters")
    plt.ylabel("Clusters")
    plt.title(title)

    # values labels
    for i in range(k):
        for j in range(k):
            plt.text(j, i, f"{M_matrix[i, j]:.2f}",
                     ha="center", va="center", color="red", fontsize=10, fontweight="bold")

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, f"C_mix_coef.png"), dpi=300)
    plt.close()


def plot_delta_heatmaps(shift_dict, q_list, p_list, save_dir=None):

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
        if save_dir:
            plt.savefig(os.path.join(save_dir, f"delta_heatmaps_{tnorm_name}.png"), dpi=300)
        plt.close()

def plot_time_comparison(timing_summary, save_dir=None):
    methods = list(timing_summary.keys())
    times = [timing_summary[m] for m in methods]

    plt.figure(figsize=(8,5))
    plt.bar(methods, times)
    plt.ylabel("Execution time (seconds)")
    plt.title("Mean execution time per method")

    plt.xticks(rotation=45)
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "time_comparison.png"), dpi=300)
    plt.close()


def plot_time_heatmap(timing_summary, save_dir=None):
    """
    Строит heatmap времени выполнения всех методов кластеризации.
    timing_summary: dict {method_name: time_value}
    """

    methods = list(timing_summary.keys())
    times = np.array([timing_summary[m] for m in methods]).reshape(1, -1)

    plt.figure(figsize=(12, 2.5))
    ax = sns.heatmap(
        times,
        annot=True,
        fmt=".4f",
        cmap="viridis",
        xticklabels=methods,
        yticklabels=["time (sec)"],
        cbar=True
    )

    plt.title("Execution Time Heatmap for Clustering Methods")
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "time_heatmap.png"), dpi=300)
    plt.close()

def plot_ferc_time_heatmaps(ferc_time_matrix, q_list, p_list, save_dir=None):
    """
    Строит heatmap времени FERC по q,p для каждого t-norm.
    ferc_time_matrix: dict {tnorm_name: 2D matrix [len(q_list), len(p_list)]}
    """

    for tnorm_name, matrix in ferc_time_matrix.items():
        plt.figure(figsize=(10, 6))

        ax = sns.heatmap(
            matrix,
            annot=True,
            fmt=".4f",
            cmap="magma",
            xticklabels=[f"{p:.2f}" for p in p_list],
            yticklabels=[f"{q:.2f}" for q in q_list]
        )

        plt.title(f"FERC Execution Time Heatmap — {tnorm_name}")
        plt.xlabel("p")
        plt.ylabel("q")
        plt.tight_layout()
        if save_dir:
            plt.savefig(os.path.join(save_dir, f"ferc_time_heatmap_{tnorm_name}.png"), dpi=300)
        plt.close()

def plot_time_heatmap_by_q(ferc_time_by_q, q_list, save_dir=None):
    """
    Heatmap времени выполнения FCM и всех FERC методов по q.
    ferc_time_by_q: dict {method_name: array(len(q_list))}
    """

    methods = list(ferc_time_by_q.keys())
    matrix = np.vstack([ferc_time_by_q[m] for m in methods])

    plt.figure(figsize=(12, 6))
    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt=".4f",
        cmap="magma",
        xticklabels=[f"{q:.2f}" for q in q_list],
        yticklabels=methods
    )

    plt.title("Execution Time Heatmap — Fuzzy Methods vs q")
    plt.xlabel("q")
    plt.ylabel("Method")
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "time_heatmap_by_q.png"), dpi=300)
    plt.close()