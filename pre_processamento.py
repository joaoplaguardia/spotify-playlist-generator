import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow import keras
from tensorflow.keras import layers
from sentence_transformers import SentenceTransformer
import re
import unidecode
import numpy as np

# Carregar CSV
df = pd.read_csv('spotify_songs.csv')

# Normalização segura do artista (tratando NaN e floats)
df['track_artist_norm'] = df['track_artist'].apply(
    lambda x: unidecode.unidecode(str(x).lower()) if pd.notna(x) else np.nan
)

# Função de normalização de títulos
def normalizar_titulo(titulo):
    if not isinstance(titulo, str):
        return ""
    t = titulo.lower()
    t = unidecode.unidecode(t)
    t = re.sub(r'\b(remaster(ed)?|live|version|edit|deluxe|mix|radio|mono|stereo)\b', '', t)
    t = re.sub(r'[\(\)\[\]]', '', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

df['track_name_norm'] = df['track_name'].apply(normalizar_titulo)

# Remover duplicados
antes = len(df)
df = df.drop_duplicates(subset=['track_name_norm', 'track_artist_norm'])
depois = len(df)
print(f"Removidos {antes - depois} registros duplicados. Novo tamanho: {depois}")

# Colunas numéricas e textuais
numericas = ['track_popularity', 'danceability', 'key', 'energy', 'loudness', 'speechiness', 'mode',
             'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms']

textuais = ['track_artist', 'track_album_name', 'playlist_genre', 'playlist_subgenre']

x = df[numericas].copy()
y = df[textuais].copy()
x = x.dropna().reset_index(drop=True)

# Normalização StandardScaler
scaler1 = StandardScaler()
X_scalled = scaler1.fit_transform(x)

# PCA
pca = PCA(n_components=12)
X_pca = pca.fit_transform(X_scalled)

# TF-IDF
tfidf = TfidfVectorizer(max_features=300)
y_combined = y.apply(lambda row: ' '.join(row.values.astype(str)), axis=1)
Y_tfidf = tfidf.fit_transform(y_combined).toarray()
print("Formato TF-IDF:", Y_tfidf.shape)

# Autoencoder
scaler2 = MinMaxScaler()
X_mm = scaler2.fit_transform(x).astype('float32')

input_dim = X_mm.shape[1]
encoder = keras.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(8, activation='relu'),
    layers.Dense(8, activation='relu')
])

decoder = keras.Sequential([
    layers.Dense(8, activation='relu'),
    layers.Dense(input_dim, activation='linear')
])

inputs = keras.Input(shape=(input_dim,))
latent = encoder(inputs)
outputs = decoder(latent)

autoencoder = keras.Model(inputs, outputs, name='autoencoder')
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(X_mm, X_mm, epochs=50, batch_size=32)

X_autoencoded = encoder.predict(X_mm)
print("Formato Autoencoder:", X_autoencoded.shape)

# Transformer
model = SentenceTransformer('all-MiniLM-L6-v2')
Y_Transformer = model.encode(
    y_combined.tolist(),
    show_progress_bar=True,
    batch_size=64
)
print("Formato Transformer:", Y_Transformer.shape)

# Preparar dados finais
X_original = X_scalled.copy()
X_pca = X_pca.copy()
X_autoencoded = X_autoencoded.copy()

# PCA para Transformer
pca_transformer = PCA(n_components=12)
X_Transformer_PCA = pca_transformer.fit_transform(Y_Transformer)
X_Transformer = np.hstack([X_Transformer_PCA, X_original])

# PCA para TF-IDF
X_Matriz = np.hstack([Y_tfidf, X_original])

print("Y_tfidf:", Y_tfidf.shape)
print("X_original:", X_original.shape)
