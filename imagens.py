import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import silhouette_score
from kmeans import minibatch_kmeans
from dbscan import dbscan_modificado
import os
from pre_processamento import X_autoencoded, df

# ========================
# CONFIGURAÇÕES
# ========================
k_kmeans = 500
eps_dbscan = 0.5
min_samples_dbscan = 30
max_points_cluster = 50

# Cria pastas
os.makedirs("clusters_output", exist_ok=True)
os.makedirs("clusters_output/cluster_tables", exist_ok=True)

df_base = df.copy()
X = X_autoencoded

print("\n===== Clustering com Autoencoder =====")

# --- MINI BATCH KMEANS ---
labels_km, centroides = minibatch_kmeans(X, k_kmeans)
score_km = silhouette_score(X, labels_km)
print(f"[MiniBatchKMeans] Silhouette Score: {score_km:.4f}")

df_km = df_base.copy()
df_km['Cluster'] = labels_km
df_km.to_csv("clusters_output/Autoencoder_KMeans.csv", index=False)

# --- DBSCAN MODIFICADO ---
labels_db_mod = dbscan_modificado(
    X, eps=eps_dbscan, min_samples=min_samples_dbscan, max_points_por_cluster=max_points_cluster
)
n_clusters_lim = len(set(labels_db_mod)) - (1 if -1 in labels_db_mod else 0)
print(f"[DBSCAN Modificado] Número de clusters: {n_clusters_lim}")

df_db_mod = df_base.copy()
df_db_mod['Cluster'] = labels_db_mod
df_db_mod.to_csv("clusters_output/Autoencoder_DBSCAN_MOD.csv", index=False)


# ========================
# FUNÇÃO PARA GERAR TABELA EM IMAGEM
# ========================
def gerar_tabela_cluster(df_clusters, algoritmo, cluster_id, linhas_por_pagina=40):
    subset = df_clusters[df_clusters['Cluster'] == cluster_id]

    if subset.empty:
        print(f"[{algoritmo}] Cluster {cluster_id} vazio, pulando...")
        return

    colunas = ['track_name', 'track_artist', 'playlist_genre', 'playlist_subgenre']
    subset = subset[colunas].copy()
    subset.columns = ['Música', 'Artista', 'Gênero', 'Subgênero']

    total = len(subset)
    paginas = int(np.ceil(total / linhas_por_pagina))

    pdf_path = f"clusters_output/cluster_tables/{algoritmo}_Cluster_{cluster_id}.pdf"

    with PdfPages(pdf_path) as pdf:
        for p in range(paginas):
            start = p * linhas_por_pagina
            end = min((p + 1) * linhas_por_pagina, total)
            parte = subset.iloc[start:end]

            fig, ax = plt.subplots(figsize=(14, 0.4 * len(parte) + 1))
            ax.axis('off')

            titulo = f"{algoritmo} - Cluster {cluster_id} ({total} músicas) - Página {p + 1}/{paginas}"
            plt.title(titulo, fontsize=14, fontweight='bold', pad=20)

            tabela = ax.table(
                cellText=parte.values,
                colLabels=parte.columns,
                cellLoc='left',
                loc='center'
            )

            tabela.auto_set_font_size(False)
            tabela.set_fontsize(9)
            tabela.scale(1, 1.3)

            for key, cell in tabela.get_celld().items():
                if key[0] == 0:  # Cabeçalho
                    cell.set_text_props(weight='bold', color='white')
                    cell.set_facecolor('#2c3e50')
                else:
                    cell.set_facecolor('#ecf0f1')

            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

    print(f"✅ Imagem salva: {pdf_path}")


# ========================
# GERA TABELAS DE EXEMPLO
# ========================
def gerar_tabelas_exemplo(df_clusters, algoritmo, n_clusters=2):
    clusters_unicos = [c for c in sorted(df_clusters['Cluster'].unique()) if c != -1]
    clusters_exemplo = clusters_unicos[:n_clusters]
    for cid in clusters_exemplo:
        gerar_tabela_cluster(df_clusters, algoritmo, cid)


print("\nGerando tabelas completas dos clusters...\n")

gerar_tabelas_exemplo(df_km, "MiniBatchKMeans", n_clusters=2)
gerar_tabelas_exemplo(df_db_mod, "DBSCAN_Modificado", n_clusters=2)

print("\n✅ Tabelas salvas em 'clusters_output/cluster_tables/'")
