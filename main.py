from experiments import run_experiments
from plots import *
import pickle
import os

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="seaborn")

k = 4           # number of clusters
dimension = 4   # data dimension: [0, 1]^d

Q_SPLITS = 10  # number of splits for q and p_attr
N_RUNS = 100    # number of experiments

q_list = np.linspace(1.5, 2.5, Q_SPLITS)

def generate_weight_vectors(n, alpha=1.0):
    return np.random.dirichlet(alpha=np.ones(dimension) * alpha, size=n)

p_uniform = True        # <<< UNIFORM ATTRIBUTES
if p_uniform:
    p_attr = np.ones(dimension) / dimension       # <<<< uniform weights for attributed
else:
    p_attr = generate_weight_vectors(1, alpha=1.0)[0]

tnorm_list = ["product", "godel", "lukasiewicz", "hamacher"]


save_dir = f"D_{dimension}/clusters_{k}"
os.makedirs(save_dir, exist_ok=True)

if __name__ == "__main__":

    df, shift_dict, M_matrix_clusters, timing_summary, time_by_q  = run_experiments(k, dimension, q_list, p_attr, tnorm_list, N_RUNS, save_dir)

    df.to_excel(f'{save_dir}/results.xlsx', index=False)

    plot_delta_heatmaps(shift_dict, q_list, save_dir)

    with open(f'{save_dir}/timing_summary.pkl', 'wb') as handle:
        pickle.dump(timing_summary, handle, protocol=pickle.HIGHEST_PROTOCOL)

    np.save(os.path.join(save_dir, "fuzzy_time_matrix.npy"), time_by_q)

    plot_time_heatmap_by_q_by_method(time_by_q, q_list, save_dir)
    plot_time_heatmap(timing_summary, save_dir)
    plot_time_comparison(timing_summary, save_dir)

    plot_combo_iterations_accuracy_facetgrid_by_q(df, [1.5, 1.722, 1.944, 2.167, 2.5], save_dir)
    plot_accuracy(df, k, save_dir)
    plot_iterations(df, k, save_dir)

