import pandas as pd
import numpy as np
from sklearn.metrics import silhouette_score
from kmeans import minibatch_kmeans, balanced_kmeans
from dbscan import dbscan, dbscan_modificado, run_hdbscan
import os
from pre_processamento import X_Matriz, X_autoencoded, X_Transformer, df, X_original

representacoes = {
    
    "Matriz": X_Matriz,
    "Autoencoder": X_autoencoded,
    "Transformer": X_Transformer
}

df_base = df.copy()  

k_kmeans = 500
eps_dbscan = 0.5
min_samples_dbscan = 30
max_points_cluster = 50

os.makedirs("clusters_output", exist_ok=True)

for nome, X in representacoes.items():
    print(f"\n===== Clustering com {nome} =====")

    # --- KMEANS ---
    labels_km, centroides = minibatch_kmeans(X, k_kmeans)
    score_km = silhouette_score(X, labels_km)
    print(f"[KMeans] Silhouette Score: {score_km:.4f}")

    df_km = df_base.copy()
    df_km['Cluster'] = labels_km
    medias = df_km.groupby('Cluster').mean(numeric_only=True)
    print(f"[KMeans] Médias por cluster:\n{medias}\n")

    # salva CSV
    df_km.to_csv(f"clusters_output/{nome}_KMeans.csv", index=False)

    # --- KMEANS BALANCEADO ---
    # labels_bkm, centroides = balanced_kmeans(X, k_kmeans)
    # score_bkm = silhouette_score(X, labels_bkm)
    # print(f"[KMeans] Silhouette Score: {score_bkm:.4f}")

    # df_bkm = df_base.copy()
    # df_bkm['Cluster'] = labels_bkm
    # medias = df_bkm.groupby('Cluster').mean(numeric_only=True)
    # print(f"[KMeans] Médias por cluster:\n{medias}\n")

    # salva CSV
    #df_bkm.to_csv(f"clusters_output/{nome}_BKMeans.csv", index=False)

    # --- DBSCAN básico ---
    labels_db = dbscan(X, eps=eps_dbscan, min_samples=min_samples_dbscan)
    n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
    print(f"[DBSCAN básico] Número de clusters: {n_clusters_db}")

    df_db = df_base.copy()
    df_db['Cluster'] = labels_db
    df_db.to_csv(f"clusters_output/{nome}_DBSCAN.csv", index=False)

    # --- DBSCAN MODIFICADO ---
    labels_db_lim = dbscan_modificado(
        X, eps=eps_dbscan, min_samples=min_samples_dbscan, max_points_por_cluster=max_points_cluster
    )
    n_clusters_lim = len(set(labels_db_lim)) - (1 if -1 in labels_db_lim else 0)
    print(f"[DBSCAN limitado] Número de clusters: {n_clusters_lim}")

    df_db_lim = df_base.copy()
    df_db_lim['Cluster'] = labels_db_lim
    df_db_lim.to_csv(f"clusters_output/{nome}_DBSCAN_MOD.csv", index=False)

    # --- HDBSCAN ---
    labels_hdb = run_hdbscan(
        X, min_samples_dbscan)
    n_clusters_hdb = len(set(labels_hdb)) - (1 if -1 in labels_hdb else 0)
    print(f"[HDBSCAN] Número de clusters: {n_clusters_hdb}")

    df_hdb = df_base.copy()
    df_hdb['Cluster'] = labels_hdb
    df_hdb.to_csv(f"clusters_output/{nome}_HDBSCAN.csv", index=False)

    # --- Mostra os primeiros 5 itens de cada cluster ---
    for alg_name, df_alg in [("KMeans", df_km), ("DBSCAN", df_db), ("DBSCAN_MOD", df_db_lim), ("HDBSCAN", df_hdb)]:
        print(f"\n[{alg_name}] Exemplos por cluster ({nome}):")
        for c in sorted(df_alg['Cluster'].unique()):
            subset = df_alg[df_alg['Cluster'] == c]
            print(f"Cluster {c} - Número de músicas: {len(subset)}")
            if 'track_name' in subset.columns and 'track_artist' in subset.columns:
                print(subset[['track_name', 'track_artist']].head(5).to_string(index=False))
