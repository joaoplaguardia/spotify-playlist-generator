import numpy as np
from pre_processamento import X_pca
from sklearn.cluster import MiniBatchKMeans

def init_centroids(X, k):
    np.random.seed(42)
    indices = np.random.choice(X.shape[0], k, replace=False)
    centroides = X[indices]
    return centroides

#centroides = init_centroids(X_pca, 3)
#print("Centroides iniciais:\n", centroides)

def atribuir_clusters(X, centroides):
    distancias = np.linalg.norm(X[:, np.newaxis] - centroides, axis=2)
    labels = np.argmin(distancias, axis=1)
    return labels

def atribuir_clusters_balanced(X, centroides, max_size=None):
    distancias = np.linalg.norm(X[:, np.newaxis] - centroides, axis=2)
    labels = np.argmin(distancias, axis=1)

    if max_size:
        cluster_counts = np.zeros(centroides.shape[0], dtype=int)
        for i in range(X.shape[0]):
            cl = labels[i]
            if cluster_counts[cl] < max_size:
                cluster_counts[cl] += 1
            else:
                sorted_idx = np.argsort(distancias[i])
                for alt_cl in sorted_idx:
                    if cluster_counts[alt_cl] < max_size:
                        labels[i] = alt_cl
                        cluster_counts[alt_cl] += 1
                        break

    return labels


#labels = atribuir_clusters(X_pca, centroides)
#print("Labels atribuídos:\n", labels[:10])


def recalcular_centroides(X, labels, k):
    novos_centroides = np.zeros((k, X.shape[1]))
    for i in range(k):
        pontos_cluster = X[labels == i]
        if len(pontos_cluster) > 0:
            novos_centroides[i] = pontos_cluster.mean(axis=0)
    return novos_centroides


#novos_centroides = recalcular_centroides(X_pca, labels, 3)
#print("Novos centroides:\n", novos_centroides)


def kmeans(X, k, max_iters=100, tol=1e-4):
    centroides = init_centroids(X, k)

    for i in range(max_iters):
        labels = atribuir_clusters(X, centroides)
        novos_centroides = recalcular_centroides(X, labels, k)

        if np.linalg.norm(novos_centroides - centroides) < tol:
            break

        centroides = novos_centroides

    return labels, centroides

def balanced_kmeans(X, k, max_size=None, max_iters=100, tol=1e-4):
    centroides = init_centroids(X, k)

    for i in range(max_iters):
        labels = atribuir_clusters_balanced(X, centroides, max_size=max_size)
        novos_centroides = recalcular_centroides(X, labels, k)

        if np.linalg.norm(novos_centroides - centroides) < tol:
            break

        centroides = novos_centroides

    return labels, centroides

def minibatch_kmeans(X, k, batch_size=512, max_iters=100, tol=1e-4, random_state=42):
    X = X.astype(np.float32)  # reduz memória pela metade

    kmeans_mb = MiniBatchKMeans(
        n_clusters=k,
        batch_size=batch_size,
        max_iter=max_iters,
        tol=tol,
        random_state=random_state,
        n_init='auto'  # usa a heurística moderna do sklearn
    )

    labels = kmeans_mb.fit_predict(X)
    centroides = kmeans_mb.cluster_centers_

    return labels, centroides