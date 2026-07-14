import numpy as np
import pandas as pd

from data import generate_data
from kmeans import run_kmeans
from fcm import run_fcm
from ferc import run_ferc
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

def run_experiments(distances, sigmas, q_list, p_list, tnorm_list, k, n_runs=10, save_dir=None):
    km_times = []
    fcm_times = []
    ferc_times_all = {tn: [] for tn in tnorm_list}
    ferc_time_matrix = {
        tn: np.zeros((len(q_list), len(p_list))) for tn in tnorm_list
    }
    ferc_time_by_q = {
        "fcm": np.zeros(len(q_list)),
        **{f"ferc_{tn}": np.zeros(len(q_list)) for tn in tnorm_list}
    }

    results = []
    shift_dict = {
        tn: {
            f'sim_{run_id}': np.zeros((len(q_list), len(p_list))) for run_id in range(n_runs)
        } for tn in tnorm_list
    }
    run_folder = None
    image_path = None
    for run_id in range(n_runs):
        if save_dir:
            run_folder = os.path.join(save_dir, f"run_{run_id}")
            os.makedirs(run_folder, exist_ok=True)
            image_path = os.path.join(run_folder, f"data_clusters_{run_id}.png")

        np.random.seed(run_id * 1000)
        # dynamic centers for this distance
        mus = make_centers(distances)
        nsamples = [300] * k

        # --- generate data ---
        X, y_true = generate_data(mus, sigmas, nsamples)
        M_matrix_clusters = mixing_matrix_k(mus, sigmas)

        # --- KMeans ---
        km_accs, fcm_accs, ferc_accs = [], [], []
        km_iters, fcm_iters, ferc_iters = [], [], []

        km_time_0 = time.time()
        km_labels, km_centers, km_iter, _ = run_kmeans(X, k)
        km_times.append(time.time() - km_time_0)

        km_accs.append(hungarian_accuracy(y_true, km_labels, k))
        km_iters.append(km_iter)

        plot_mixing_heatmap(M_matrix_clusters, save_dir=run_folder)

        for qi, q in enumerate(q_list):
            q = q.round(3)
            # --- FCM ---
            fcm_time_0 = time.time()
            fcm_labels, fcm_centers, fcm_iter, _ = run_fcm(X, k, q)
            fcm_time = time.time() - fcm_time_0
            fcm_times.append(fcm_time)

            fcm_accs.append(hungarian_accuracy(y_true, fcm_labels, k))
            fcm_iters.append(fcm_iter)
            ferc_time_by_q["fcm"][qi] += fcm_time

            for pi, p_val in enumerate(p_list):
                p_val = p_val.round(3)
                if save_dir:
                    image_path = os.path.join(run_folder, f"data_clusters_q_{q:.3f}_p_{p_val}.png")
                p_attr = np.array([p_val, 1 - p_val])

                # --- FERC for all t-norms ---
                ferc_times = {}

                for tnorm_name in tnorm_list:
                    ferc_time_0 = time.time()
                    ferc_labels, ferc_iter, _, ferc_centers = run_ferc(
                        X, k, q, p_attr, tnorm_name
                    )
                    ferc_time = time.time() - ferc_time_0
                    ferc_times_all[tnorm_name].append(ferc_time)
                    ferc_time_matrix[tnorm_name][qi, pi] = ferc_time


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
                    "run_id": run_id,
                    "q": q,
                    "p": p_val,

                    "km_mean_acc": np.mean(km_accs),
                    "km_mean_iter": np.mean(km_iters),

                    "fcm_mean_acc": np.mean(fcm_accs),
                    "fcm_mean_iter": np.mean(fcm_iters),

                    "ferc_mean_acc": np.mean(ferc_accs),
                    "ferc_mean_iter": np.mean(ferc_iters)
                })

                if pi == round(len(p_list)/2, 0):
                    plot_final_comparison_with_centers(
                        X,
                        y_true,
                        km_labels,
                        km_centers,
                        fcm_labels,
                        fcm_centers,
                        ferc_labels,
                        ferc_centers,
                        title_suffix=f"(q={q}, p={p_attr})",
                        save_dir=image_path
                    )
                    ferc_time_by_q[f"ferc_{tnorm_name}"][qi] += ferc_time

        for key in ferc_time_by_q:
            ferc_time_by_q[key] /= n_runs

        timing_summary = {
            "kmeans": np.mean(km_times),
            "fcm": np.mean(fcm_times),
            **{f"ferc_{tn}": np.mean(ferc_times_all[tn]) for tn in tnorm_list}
        }
    return pd.DataFrame(results), shift_dict, M_matrix_clusters, timing_summary, ferc_time_matrix, ferc_time_by_q
