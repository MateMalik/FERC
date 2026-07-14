from experiments import run_experiments
from plots import *
import pickle
import os


k = 5
QP_SPLITS = 10
N_SIMULATIONS = 100

q_list = np.linspace(1.5, 2.5, QP_SPLITS)
p_list = np.linspace(0.0, 1.0, QP_SPLITS)
tnorm_list = ["product", "godel", "lukasiewicz", "hamacher"]
distances = np.linspace(0.1, 0.9, k)
sigmas = [0.05]*k

save_dir = f"clusters_{k}"
os.makedirs(save_dir, exist_ok=True)

if __name__ == "__main__":
    df, shift_dict, M_matrix_clusters, timing_summary, ferc_time_matrix, ferc_time_by_q   = run_experiments(distances, sigmas, q_list, p_list, tnorm_list, k, N_SIMULATIONS, save_dir)
    df.to_excel(f'{save_dir}/results.xlsx', index=False)


    with open(f'{save_dir}/timing_summary.pkl', 'wb') as handle:
        pickle.dump(timing_summary, handle, protocol=pickle.HIGHEST_PROTOCOL)

    np.save(os.path.join(save_dir, "ferc_time_matrix.npy"), ferc_time_matrix)
    np.save(os.path.join(save_dir, "ferc_time_by_q.npy"), ferc_time_by_q)

    plot_time_heatmap_by_q(ferc_time_by_q, q_list, save_dir)
    plot_time_heatmap(timing_summary, save_dir)
    plot_ferc_time_heatmaps(ferc_time_matrix, q_list, p_list, save_dir)
    plot_delta_heatmaps(shift_dict, q_list, p_list, save_dir)

    plot_3d_center_shift_separate(q_list, p_list, shift_dict, save_dir)

    plot_accuracy(df, k, save_dir)
    plot_iterations(df, k, save_dir)
    plot_time_comparison(timing_summary, save_dir)
