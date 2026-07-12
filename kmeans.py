import os
os.environ["OMP_NUM_THREADS"] = "3"

from sklearn.cluster import KMeans

def run_kmeans(X, k):
    km = KMeans(n_clusters=k, n_init=10)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return labels, centers, km.n_iter_, None
