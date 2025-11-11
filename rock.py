import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os

# ========================
# CARREGA OS RESULTADOS DO DBSCAN MODIFICADO
# ========================
df_db_mod = pd.read_csv("clusters_output/Autoencoder_DBSCAN_MOD.csv")

# Verifica colunas necessárias
colunas = ['track_name', 'track_artist', 'playlist_genre', 'playlist_subgenre', 'Cluster']
for c in colunas:
    if c not in df_db_mod.columns:
        raise ValueError(f"Coluna ausente: {c}")

# Normaliza textos pra facilitar busca
df_db_mod['playlist_genre'] = df_db_mod['playlist_genre'].astype(str).str.lower()
df_db_mod['playlist_subgenre'] = df_db_mod['playlist_subgenre'].astype(str).str.lower()

# ========================
# PROCURA CLUSTERS COM MÚSICAS DE ROCK
# ========================
clusters_rock = (
    df_db_mod[df_db_mod['playlist_genre'].str.contains('rock', case=False, na=False) |
              df_db_mod['playlist_subgenre'].str.contains('rock', case=False, na=False)]['Cluster']
    .unique()
)

if len(clusters_rock) == 0:
    print("⚠️ Nenhum cluster contendo músicas de gênero 'rock' foi encontrado.")
    exit()

print(f"\n🎸 Foram encontrados {len(clusters_rock)} clusters contendo músicas de rock:\n")
for cid in clusters_rock:
    subset = df_db_mod[df_db_mod['Cluster'] == cid]
    generos = subset['playlist_genre'].value_counts().head(3).index.tolist()
    print(f"Cluster {cid} — {len(subset)} músicas — gêneros principais: {', '.join(generos)}")

# ========================
# PERMITE O USUÁRIO ESCOLHER QUAL GERAR
# ========================
try:
    cluster_escolhido = int(input("\nDigite o número do cluster que você quer gerar a tabela: "))
except ValueError:
    print("Entrada inválida.")
    exit()

if cluster_escolhido not in clusters_rock:
    print("❌ Cluster inválido ou não contém músicas de rock.")
    exit()

# ========================
# GERA TABELA DO CLUSTER ESCOLHIDO
# ========================
subset = df_db_mod[df_db_mod['Cluster'] == cluster_escolhido]
subset = subset[['track_name', 'track_artist', 'playlist_genre', 'playlist_subgenre']]
subset.columns = ['Música', 'Artista', 'Gênero', 'Subgênero']

# Cria pasta
os.makedirs("clusters_output/cluster_tables", exist_ok=True)

pdf_path = f"clusters_output/cluster_tables/DBSCAN_Modificado_Rock_Cluster_{cluster_escolhido}.pdf"

linhas_por_pagina = 40
total = len(subset)
paginas = int(np.ceil(total / linhas_por_pagina))

with PdfPages(pdf_path) as pdf:
    for p in range(paginas):
        start = p * linhas_por_pagina
        end = min((p + 1) * linhas_por_pagina, total)
        parte = subset.iloc[start:end]

        fig, ax = plt.subplots(figsize=(14, 0.4 * len(parte) + 1))
        ax.axis('off')

        titulo = f"DBSCAN Modificado - Cluster {cluster_escolhido} (Rock) - Página {p + 1}/{paginas}"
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

print(f"\n✅ Tabela do cluster {cluster_escolhido} salva em: {pdf_path}")
