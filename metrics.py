import numpy as np
from scipy.optimize import linear_sum_assignment



def hungarian_accuracy(y_true, y_pred, k):
    cost = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            cost[i, j] = np.sum((y_true == i) & (y_pred == j))
    row, col = linear_sum_assignment(-cost)
    return cost[row, col].sum() / len(y_true)

def mixing_matrix_k(centers, sigmas):
    k = centers.shape[0]
    M = np.zeros((k, k))

    for i in range(k):
        for j in range(k):
            if i == j:
                M[i, j] = 0.0
            else:
                d = np.linalg.norm(centers[i] - centers[j])
                sigma_i = np.mean(sigmas[i])
                sigma_j = np.mean(sigmas[j])
                M[i, j] = d / (sigma_i + sigma_j)

    return M