import numpy as np
import pandas as pd

from data import generate_data
from kmeans import run_kmeans
from fcm import run_fcm
from ferc import run_ferc_fcm
from metrics import *

from plots import *


# --- dynamic center generator ---
def make_centers(distances):
    centers = []
    print(f'distances: {distances}')

    for dist in distances:
        centers.append(np.array([
            dist * np.random.rand(),
            dist * np.random.rand()
        ]))
    return np.array(centers)

def run_experiments(distances, sigmas, q_list, p_list, tnorm_list, k, n_runs=10):
    results = []
    # acc_matrix = np.zeros((len(q_list), len(p_list)))
    shift_dict = {
        tn: {
            f'sim_{run_id}': np.zeros((len(q_list), len(p_list))) for run_id in range(n_runs)
        } for tn in tnorm_list
    }
    for run_id in range(n_runs):

        np.random.seed(run_id * 1000)
        # dynamic centers for this distance
        mus = make_centers(distances)
        nsamples = [500] * k

        # --- generate data ---
        X, y_true = generate_data(mus, sigmas, nsamples)
        M_matrix_clusters = mixing_matrix_k(mus, sigmas)

        # --- KMeans ---
        km_accs, fcm_accs, ferc_accs = [], [], []
        km_iters, fcm_iters, ferc_iters = [], [], []
        km_labels, km_centers, km_iter, _ = run_kmeans(X, k)
        km_accs.append(hungarian_accuracy(y_true, km_labels, k))
        km_iters.append(km_iter)

        plot_mixing_heatmap(M_matrix_clusters)

        for qi, q in enumerate(q_list):
            # --- FCM ---
            fcm_labels, fcm_centers, fcm_iter, _ = run_fcm(X, k, q)
            fcm_accs.append(hungarian_accuracy(y_true, fcm_labels, k))
            fcm_iters.append(fcm_iter)

            for pi, p_val in enumerate(p_list):

                p_attr = np.array([p_val, 1 - p_val])

                # --- FERC for all t-norms ---
                for tnorm_name in tnorm_list:

                    ferc_labels, ferc_iter, _, _, ferc_centers = run_ferc_fcm(
                        X, k, q, p_attr, tnorm_name
                    )

                    acc = hungarian_accuracy(y_true, ferc_labels, k)
                    ferc_accs.append(acc)
                    ferc_iters.append(ferc_iter)

                    # center shift
                    shift = np.mean(np.linalg.norm(ferc_centers - mus, axis=1))
                    # print(f'tnorm_name = {tnorm_name}, qi = {q}, pi = {p_val}, shift = {shift:.4f}')
                    shift_dict[tnorm_name][f'sim_{run_id}'][qi][pi] = shift

                # acc_matrix[qi, pi] = np.mean(ferc_accs)

                # --- store aggregated results ---
                results.append({
                    "iter": run_id,
                    "q": q,
                    "p": p_val,

                    "km_mean_acc": np.mean(km_accs),
                    "km_mean_iter": np.mean(km_iters),

                    "fcm_mean_acc": np.mean(fcm_accs),
                    "fcm_mean_iter": np.mean(fcm_iters),

                    "ferc_mean_acc": np.mean(ferc_accs),
                    "ferc_mean_iter": np.mean(ferc_iters),
                })

                if p_val == 0.5:
                    plot_final_comparison_with_centers(
                        X,
                        y_true,
                        km_labels,
                        km_centers,
                        fcm_labels,
                        fcm_centers,
                        ferc_labels,
                        ferc_centers,
                        title_suffix=f"(q={q}, p={p_attr})"
                    )

    return pd.DataFrame(results), shift_dict, M_matrix_clusters
