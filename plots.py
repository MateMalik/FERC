import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import seaborn as sns

def get_optimal_q(df, metric):
    # --- LEFT PANEL: KMeans & FCM ---
    df_ferc_best_params = df[df[metric] == df[metric].max()]
    df_ferc_opt = df[(df["q"] == df_ferc_best_params["q"].max())]
    return df_ferc_opt.q.max()


def plot_accuracy(df, k, save_dir=None):

    plt.figure(figsize=(7, 5))

    # --- LEFT PANEL: KMeans & FCM ---

    q = get_optimal_q(df, "ferc_mean_acc")
    df_ferc_opt = df[(df["q"] == q)].groupby(["run_id", "q"], as_index=False).mean()

    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["km_mean_acc"], "-", label="KMeans")
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["fcm_mean_acc"], "-", label="FCM")
    plt.plot(df_ferc_opt["run_id"], df_ferc_opt["ferc_mean_acc"], "-", label="FERC")


    plt.xlabel("Simulation")
    plt.ylabel("Mean accuracy")
    plt.ylim(0, 1.1)
    plt.title(f"Accuracy comparison (clusters={k}, q={q})")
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

    q = get_optimal_q(df, "ferc_mean_iter")
    df_ferc_q_min = df[(df["q"] == 1.5)].groupby(["run_id", "q"], as_index=False).mean()
    df_ferc_q_mean = df[(df["q"] == 1.944)].groupby(["run_id", "q"], as_index=False).mean()
    df_ferc_q_max = df[(df["q"] == 2.5)].groupby(["run_id", "q"], as_index=False).mean()

    plt.figure(figsize=(16, 10))
    plt.plot(df_ferc_q_min["run_id"], df_ferc_q_min["km_mean_iter"], "-", label="KMeans")
    plt.plot(df_ferc_q_min["run_id"], df_ferc_q_min["fcm_mean_iter"], "-", label="FCM q=1.5")
    plt.plot(df_ferc_q_mean["run_id"], df_ferc_q_mean["fcm_mean_iter"], "-", label="FCM q=2.056")
    plt.plot(df_ferc_q_max["run_id"], df_ferc_q_max["fcm_mean_iter"], "-", label="FCM q=2.5")

    plt.plot(df_ferc_q_min["run_id"], df_ferc_q_min["ferc_mean_iter"], "-", label="FERC q=1.5")
    plt.plot(df_ferc_q_mean["run_id"], df_ferc_q_mean["ferc_mean_iter"], "-", label="FERC q=2.056")
    plt.plot(df_ferc_q_max["run_id"], df_ferc_q_max["ferc_mean_iter"], "-", label="FERC q=2.5")

    plt.xlabel("Simulation")
    plt.ylabel("Mean iterations")
    plt.title(f"Iterations comparison (clusters={k}, q={q})")
    plt.grid(True)
    plt.legend()

    unique_run_id = sorted(df["run_id"].unique())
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
    # tick labels with larger font
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.title(f"True labels", fontsize=20)

    plt.grid(True)

    # --- KMeans ---
    plt.subplot(2, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=km_labels, cmap="tab10", s=20)
    plt.scatter(km_centers[:, 0], km_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.title(f"KMeans", fontsize=20)
    plt.grid(True)

    # --- FCM ---
    plt.subplot(2, 2, 3)
    plt.scatter(X[:, 0], X[:, 1], c=fcm_labels, cmap="tab10", s=20)
    plt.scatter(fcm_centers[:, 0], fcm_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.title(f"Fuzzy C-Means {title_suffix}", fontsize=20)
    plt.grid(True)

    # --- FERC ---
    plt.subplot(2, 2, 4)
    plt.scatter(X[:, 0], X[:, 1], c=ferc_labels, cmap="tab10", s=20)
    plt.scatter(ferc_centers[:, 0], ferc_centers[:, 1],
                c="red", marker="X", s=120, edgecolor="black")
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.title(f"FERC {title_suffix}", fontsize=20)
    plt.grid(True)

    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir, dpi=300)
    plt.close()

def plot_mixing_heatmap(M_matrix, title="Cluster mixing coefficient M(i,j)", save_dir=None):

    k = M_matrix.shape[0]

    plt.figure(figsize=(16, 10))
    im = plt.imshow(M_matrix, cmap="viridis", origin="lower")

    # colorbar with larger font
    cbar = plt.colorbar(im)
    cbar.ax.tick_params(labelsize=20)      # tick labels
    cbar.set_label("Mixing coefficient M", fontsize=22)

    # axis labels with larger font
    plt.xlabel("Clusters", fontsize=22)
    plt.ylabel("Clusters", fontsize=22)
    plt.title(title, fontsize=32)

    # tick labels with larger font
    plt.xticks(ticks=np.arange(k), labels=[f"c{j}" for j in range(k)], fontsize=24)
    plt.yticks(ticks=np.arange(k), labels=[f"c{i}" for i in range(k)], fontsize=24)

    # values labels
    for i in range(k):
        for j in range(k):
            plt.text(j, i, f"{M_matrix[i, j]:.2f}",
                     ha="center", va="center",
                     color="red", fontsize=24, fontweight="bold")

    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "C_mix_coef.png"), dpi=300)
    plt.close()


def plot_delta_heatmaps(shift_dict, q_list, save_dir=None):

    # list of methods (t-norms + FCM)
    alg_names = list(shift_dict.keys())
    n_alg = len(alg_names)
    n_q = len(q_list)

    # form the matrix: Δ(q, method)
    delta_matrix = np.zeros((n_q, n_alg))

    for j, alg in enumerate(alg_names):
        delta_matrix[:, j] = shift_dict[alg]

    plt.figure(figsize=(10, 6))

    plt.imshow(
        delta_matrix,
        cmap="RdYlGn_r",   # green → yellow → red
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(label="Center shift Δ")

    plt.xticks(
        ticks=np.arange(n_alg),
        labels=alg_names,
        rotation=45,
        ha="right"
    )
    plt.yticks(
        ticks=np.arange(n_q),
        labels=[f"{q:.3f}" for q in q_list]
    )

    plt.xlabel("Clustering algorithm (t-norms + FCM)")
    plt.ylabel("q (fuzzifier)")
    plt.title("Δ(q, method) heatmap")

    for i in range(n_q):
        for j in range(n_alg):
            plt.text(
                j, i,
                f"{delta_matrix[i, j]:.3f}",
                ha="center", va="center",
                color="black", fontsize=9
            )

    plt.tight_layout()

    if save_dir:
        plt.savefig(os.path.join(save_dir, "delta_heatmap_algorithms.png"), dpi=300)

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

def plot_pairwise_all_methods(X, labels, tite, save_dir=None):
    """
    X          : numpy array (n_samples, d)
    km_labels  : KMeans labels
    fcm_labels : FCM labels
    ferc_labels: FERC labels
    """

    def enlarge_fonts(g, labelsize=14, ticksize=12, legendsize=14):
        # Axes labels + ticks
        for ax in g.fig.axes:
            ax.set_xlabel(ax.get_xlabel(), fontsize=labelsize)
            ax.set_ylabel(ax.get_ylabel(), fontsize=labelsize)
            ax.tick_params(axis='both', labelsize=ticksize)

        # Legend (if exists)
        if g._legend is not None:
            for text in g._legend.texts:
                text.set_fontsize(legendsize)
            g._legend.set_title(g._legend.get_title().set_fontsize(legendsize))

    d = X.shape[1]
    attr_names = [f"attr_{i+1}" for i in range(d)]

    # Build base DataFrame
    df_base = pd.DataFrame(X, columns=attr_names)

    # --- TRUE LABELS ---
    df_true = df_base.copy()
    df_true["cluster"] = labels
    g = sns.pairplot(df_true,
                     hue="cluster",
                     diag_kind="kde",
                     corner=True,
                     plot_kws={"s": 20, "alpha": 0.6})
    g.map_lower(sns.kdeplot, levels=4, color=".2")
    g.fig.suptitle(tite, fontsize=24)
    enlarge_fonts(g)

    if save_dir:
        g.fig.savefig(save_dir, dpi=300)
    plt.close(g.fig)


def plot_time_heatmap_by_q_by_method(time_by_q, q_list, save_dir=None):

    alg_names = list(time_by_q.keys())
    n_alg = len(alg_names)
    n_q = len(q_list)

    time_matrix = np.zeros((n_q, n_alg))

    for j, alg in enumerate(alg_names):
        # shift_dict[alg] должен быть shape (len(q_list),)
        time_matrix[:, j] = time_by_q[alg]

    plt.figure(figsize=(10, 6))

    plt.imshow(
        time_matrix,
        cmap="RdYlGn_r",
        origin="lower",
        aspect="auto"
    )

    plt.colorbar(label="time (sec)")

    plt.xticks(
        ticks=np.arange(n_alg),
        labels=alg_names,
        rotation=45,
        ha="right"
    )
    plt.yticks(
        ticks=np.arange(n_q),
        labels=[f"{q:.3f}" for q in q_list]
    )

    plt.xlabel("Clustering algorithm (t-norms + FCM)")
    plt.ylabel("q (fuzzifier)")
    plt.title("Execution Time Heatmap for Clustering Methods")

    for i in range(n_q):
        for j in range(n_alg):
            plt.text(
                j, i,
                f"{time_matrix[i, j]:.3f}",
                ha="center", va="center",
                color="black", fontsize=9
            )

    plt.tight_layout()

    if save_dir:
        plt.savefig(os.path.join(save_dir, "runtime_heatmap_by_q_by_method.png"), dpi=300)

    plt.close()

def plot_combo_iterations_accuracy_facetgrid_by_q(df, q_values, save_dir=None):

    # --- filtering q ---
    df = df[df["q"].isin(q_values)]

    # ---  agg run_id and q ---
    df_group = df.groupby(["q", "run_id"]).mean().reset_index()

    # --- KMeans ---
    km_df = df_group.groupby("run_id").mean().reset_index()

    # --- FCM/FERC ---
    fcm_df = df_group.copy()
    fcm_df["iterations"] = fcm_df["fcm_mean_iter"]
    fcm_df["accuracy"] = fcm_df["fcm_mean_acc"]

    ferc_df = df_group.copy()
    ferc_df["iterations"] = ferc_df["ferc_mean_iter"]
    ferc_df["accuracy"] = ferc_df["ferc_mean_acc"]

    row_colors = {
        0: "#f0f8ff",  # KMeans
        1: "#f5fff0",  # FCM
        2: "#fff7f0"  # FERC
    }

    sns.set(style="whitegrid")

    n_q = len(q_values)

    # ---  GridSpec: 3 rows × n_q columns ---
    fig = plt.figure(figsize=(5 * n_q, 12))

    # spaces between subplots
    gs = fig.add_gridspec(
        3, n_q,
        wspace=0.5,   # horizontal spaces
        hspace=0.3    # vertical spaces
    )

    # ============================================================
    # 1) First Row — KMeans merged in row
    # ============================================================

    ax_main = fig.add_subplot(gs[0, :])
    ax_main.set_facecolor(row_colors[0])

    sns.barplot(
        data=km_df,
        x="run_id",
        y="km_mean_iter",
        color="skyblue",
        ax=ax_main
    )

    ax2 = ax_main.twinx()
    sns.lineplot(
        data=km_df,
        x="run_id",
        y="km_mean_acc",
        color="red",
        marker="o",
        linewidth=2,
        ax=ax2
    )

    # --- axis labels ---
    ax_main.set_ylabel("Iterations", labelpad=12)
    ax2.set_ylabel("Accuracy", labelpad=12)
    ax2.set_ylim(0, 1.1)

    # --- limmiting xticks ---
    ticks = ax_main.get_xticks()
    if len(ticks) > 10:
        step = max(1, len(ticks) // 10)
        ax_main.set_xticks(ticks[::step])

    ax_main.tick_params(axis="x", pad=8)
    ax_main.tick_params(axis="y", pad=6)
    ax2.tick_params(axis="y", pad=6)

    # ============================================================
    # 2) Second Row — FCM by q
    # ============================================================

    for j, q in enumerate(q_values):
        ax_fcm = fig.add_subplot(gs[1, j])
        ax_fcm.set_facecolor(row_colors[1])

        data_fcm = fcm_df[fcm_df["q"] == q]

        sns.barplot(
            data=data_fcm,
            x="run_id",
            y="iterations",
            color="skyblue",
            ax=ax_fcm
        )

        ax2_fcm = ax_fcm.twinx()
        sns.lineplot(
            data=data_fcm,
            x="run_id",
            y="accuracy",
            color="red",
            marker="o",
            linewidth=2,
            ax=ax2_fcm
        )

        ax2_fcm.set_ylim(0, 1.1)

        ax_fcm.set_ylabel("Iterations", labelpad=6)
        ax2_fcm.set_ylabel("Accuracy", labelpad=6)

        ticks = ax_fcm.get_xticks()
        if len(ticks) > 10:
            step = max(1, len(ticks) // 10)
            ax_fcm.set_xticks(ticks[::step])

        ax_fcm.tick_params(axis="x", pad=8)
        ax_fcm.tick_params(axis="y", pad=6)
        ax2_fcm.tick_params(axis="y", pad=6)

    # ============================================================
    # 3) Third Row — FERC by q
    # ============================================================

    for j, q in enumerate(q_values):
        ax_ferc = fig.add_subplot(gs[2, j])
        ax_ferc.set_facecolor(row_colors[2])

        data_ferc = ferc_df[ferc_df["q"] == q]

        sns.barplot(
            data=data_ferc,
            x="run_id",
            y="iterations",
            color="skyblue",
            ax=ax_ferc
        )

        ax2_ferc = ax_ferc.twinx()
        sns.lineplot(
            data=data_ferc,
            x="run_id",
            y="accuracy",
            color="red",
            marker="o",
            linewidth=2,
            ax=ax2_ferc
        )

        ax2_ferc.set_ylim(0, 1.1)

        # --- axis labels ---
        ax_ferc.set_ylabel("Iterations", labelpad=6)
        ax2_ferc.set_ylabel("Accuracy", labelpad=6)

        ticks = ax_ferc.get_xticks()
        if len(ticks) > 10:
            step = max(1, len(ticks) // 10)
            ax_ferc.set_xticks(ticks[::step])

        ax_ferc.tick_params(axis="x", pad=8)
        ax_ferc.tick_params(axis="y", pad=6)
        ax2_ferc.tick_params(axis="y", pad=6)

    # ============================================================
    # Row names (Methods)
    # ============================================================

    fig.text(0.02, 0.83, "KMeans", fontsize=16, fontweight="bold", va="center")
    fig.text(0.02, 0.50, "FCM", fontsize=16, fontweight="bold", va="center")
    fig.text(0.02, 0.17, "FERC", fontsize=16, fontweight="bold", va="center")

    # ============================================================
    # Columns names (q)
    # ============================================================

    for j, q in enumerate(q_values):
        fig.text(
            0.12 + j * (0.76 / (n_q - 1)),
            0.94,
            f"q = {q}",
            fontsize=16,
            fontweight="bold",
            ha="center"
        )

    # --- The title ---
    fig.suptitle(
        "Iterations & Accuracy Comparison",
        fontsize=18,
        y=1.0  # подняли выше
    )

    plt.subplots_adjust(
        top=0.92,
        bottom=0.06,
        left=0.1,
        right=0.93
    )

    if save_dir:
        plt.savefig(os.path.join(save_dir, "combo_iterations_accuracy_methods_by_q.png"), dpi=300)

    plt.close()