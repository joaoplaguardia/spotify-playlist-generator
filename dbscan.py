import numpy as np
from sklearn.metrics import pairwise_distances
import hdbscan
import pandas as pd


def dbscan(X, eps=0.5, min_samples=14):
    n = X.shape[0]
    labels = np.full(n, -1, dtype=int)  # -1 = noise
    cluster_id = 0

    # matriz de distâncias pré-computada (otimiza busca de vizinhos)
    D = pairwise_distances(X)

    for i in range(n):
        if labels[i] != -1:  # já visitado
            continue

        # encontra vizinhos do ponto i
        neighbors = np.where(D[i] <= eps)[0]

        if len(neighbors) < min_samples:
            labels[i] = -1  # ruído
            continue

        # inicia novo cluster
        labels[i] = cluster_id
        cluster_points = set(neighbors)

        # expansão do cluster
        while cluster_points:
            j = cluster_points.pop()
            if labels[j] == -1:
                labels[j] = cluster_id
            if labels[j] != -1:
                continue

            labels[j] = cluster_id
            j_neighbors = np.where(D[j] <= eps)[0]
            if len(j_neighbors) >= min_samples:
                cluster_points.update(j_neighbors)

        cluster_id += 1

    return labels

def dbscan_modificado(X, eps=0.5, min_samples=14, max_points_por_cluster=50):

    n = X.shape[0]
    labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    D = pairwise_distances(X)

    for i in range(n):
        if labels[i] != -1:
            continue

        neighbors = np.where(D[i] <= eps)[0]

        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        cluster_points = set(neighbors)

        while cluster_points and np.sum(labels == cluster_id) < max_points_por_cluster:
            j = cluster_points.pop()

            if labels[j] == -1:
                labels[j] = cluster_id
            if labels[j] != -1:
                continue

            labels[j] = cluster_id
            j_neighbors = np.where(D[j] <= eps)[0]
            if len(j_neighbors) >= min_samples:
                cluster_points.update(j_neighbors)

        cluster_id += 1

    return labels


def run_hdbscan(X, min_cluster_size=50):

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = clusterer.fit_predict(X)
    return labels

