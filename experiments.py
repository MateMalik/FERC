from data import generate_data
from kmeans import run_kmeans
from fcm import run_fcm
from ferc import *
from metrics import *

from plots import *
import os

import time


# --- dynamic center generator ---
def make_centers(distances):
    centers = []

    for dist in distances:
        centers.append(np.array([
            dist * np.random.rand(),
            dist * np.random.rand()
        ]))
    return np.array(centers)

def run_experiments(k, dimension, q_list, p_list, tnorm_list, n_runs=10, save_dir=None):
    fuzzy_algs = ["product", "godel", "lukasiewicz", "hamacher", "fcm"]

    results = []
    shift_dict_alg = {alg: [] for alg in fuzzy_algs}
    time_by_q = {alg: [] for alg in fuzzy_algs}


    delta_runs = {alg: [[] for _ in q_list] for alg in fuzzy_algs}
    time_runs = {alg: [[] for _ in q_list] for alg in fuzzy_algs}

    run_folder = None
    for run_id in range(n_runs):
        print(f"Running run {run_id}")
        np.random.seed(run_id * 999)
        centers = np.random.uniform(0, 1, size=(k, dimension))
        sigmas = np.random.uniform(low=0.01, high=0.07, size=(k, dimension))

        # Number of samples in each cluster
        nsamples = [300] * k

        if save_dir:
            run_folder = os.path.join(save_dir, f"run_{run_id}")
            image_pairwise = os.path.join(run_folder, f"pairwise_clusters")
            os.makedirs(image_pairwise, exist_ok=True)

        # --- generate data ---
        np.random.seed(run_id * 1000)
        X, y_true = generate_data(centers, sigmas, nsamples)
        M_matrix_clusters = mixing_matrix_k(centers, sigmas)

        # --- KMeans ---
        km_accs = []
        km_iters = []

        km_time_0 = time.time()
        km_labels, km_centers, km_iter, _ = run_kmeans(X, k)
        km_time = time.time() - km_time_0


        km_accs.append(hungarian_accuracy(y_true, km_labels, k))
        km_iters.append(km_iter)

        plot_mixing_heatmap(M_matrix_clusters, save_dir=run_folder)

        for qi, q in enumerate(q_list):
            q = q.round(3)
            fcm_iters, ferc_iters = [], []
            fcm_accs, ferc_accs = [], []

            # --- FCM ---
            fcm_time_0 = time.time()
            fcm_labels, fcm_centers, fcm_iter, _ = run_fcm(X, k, q)
            fcm_time = time.time() - fcm_time_0
            time_runs["fcm"][qi].append(fcm_time)

            fcm_shift = np.mean(np.linalg.norm(fcm_centers - centers, axis=1))
            delta_runs["fcm"][qi].append(fcm_shift)
            # print(f'run_id = {run_id}, q = {q}, fcm_shift = {fcm_shift}')
            fcm_accs.append(hungarian_accuracy(y_true, fcm_labels, k))
            fcm_iters.append(fcm_iter)

            if save_dir:
                image_path = os.path.join(run_folder, f"data_clusters_q_{q:.3f}.png")

            for tnorm_name in tnorm_list:
                if save_dir:
                    image_pairwise_t_norm = os.path.join(image_pairwise, tnorm_name)
                    os.makedirs(image_pairwise_t_norm, exist_ok=True)
                ferc_time_0 = time.time()

                ferc_labels, ferc_iter, _, ferc_centers = run_ferc(
                    X, k, q, p_list, tnorm_name
                )
                ferc_time = time.time() - ferc_time_0

                time_runs[tnorm_name][qi].append(ferc_time)

                # if (qi == 0)|(qi == 9):
                plot_pairwise_all_methods(X, ferc_labels, f"Clustering Method: FERC - {tnorm_name} - q={q:.4f}", os.path.join(image_pairwise_t_norm, f"{tnorm_name}_q_{q}.png"))

                acc = hungarian_accuracy(y_true, ferc_labels, k)
                ferc_accs.append(acc)
                ferc_iters.append(ferc_iter)

                # center shift
                ferc_shift = np.mean(np.linalg.norm(ferc_centers - centers, axis=1))
                delta_runs[tnorm_name][qi].append(ferc_shift)
                # print(f'run_id = {run_id}, q = {q}, tnorm_name = {tnorm_name}, ferc_shift = {ferc_shift}')
                # print(f'run_id = {run_id}, q = {q}, fcm_accs = {fcm_accs}, fcm_accs_mean = {np.mean(fcm_accs):.4f}')

                # if (qi == 0)|(qi == 9):
                plot_final_comparison_with_centers(
                    X,
                    y_true,
                    km_labels,
                    km_centers,
                    fcm_labels,
                    fcm_centers,
                    ferc_labels,
                    ferc_centers,
                    title_suffix=f"(q={q})",
                    save_dir=image_path
                )

            results.append({
                "run_id": run_id,
                "q": q,

                "km_mean_acc": np.mean(km_accs),
                "km_mean_iter": np.mean(km_iters),

                "fcm_mean_acc": np.mean(fcm_accs),
                "fcm_mean_iter": np.mean(fcm_iters),

                "ferc_mean_acc": np.mean(ferc_accs),
                "ferc_mean_iter": np.mean(ferc_iters)
            })


        timing_summary = {
            "fcm": np.mean(time_runs['fcm']),
            **{f"ferc_{tn}": np.mean(time_runs[tn]) for tn in tnorm_list}
        }

    for alg in fuzzy_algs:
        for qi in range(len(q_list)):
            mean_delta_q = np.mean(delta_runs[alg][qi])
            shift_dict_alg[alg].append(mean_delta_q)

            mean_time_q = np.mean(time_runs[alg][qi])
            time_by_q[alg].append(mean_time_q)

    return pd.DataFrame(results), shift_dict_alg, M_matrix_clusters, timing_summary, time_by_q
