from experiments import run_experiments
from plots import *

k = 3
q_list = np.linspace(1.5, 2.5, 5)
p_list = np.linspace(0.0, 1.0, 5)
tnorm_list = ["product", "godel", "lukasiewicz", "hamacher"]
distances = np.linspace(0.1, 0.9, k)
sigmas = [0.05]*k



if __name__ == "__main__":
    df, shift_dict, M_matrix_clusters = run_experiments(distances, sigmas, q_list, p_list, tnorm_list, k, 5)
    plot_delta_heatmaps(shift_dict, q_list, p_list)
    plot_3d_center_shift_separate(q_list, p_list, shift_dict)
    # df.to_excel("experiments_result.xlsx")
    # print(df)
    plot_accuracy(df, k)
    plot_iterations(df, k)
