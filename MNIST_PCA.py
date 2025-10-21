import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Charger les données MNIST
print("Chargement des données MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data, mnist.target
X = X / 255.0  # Normalisation entre 0 et 1

# Standardiser les données (important pour la PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Appliquer la PCA (2 composantes pour la visualisation)
print("Application de la PCA...")
pca = PCA(n_components=100)
X_pca = pca.fit_transform(X_scaled)

# Visualisation des deux premières composantes principales
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y.astype(int), cmap='tab10', alpha=0.5, s=5)
plt.colorbar(scatter, ticks=range(10), label='Chiffre')
plt.xlabel('Première composante principale')
plt.ylabel('Deuxième composante principale')
plt.title('Projection PCA des données MNIST')
plt.grid()
plt.show()

# Variance expliquée
print("Variance expliquée par chaque composante :", pca.explained_variance_ratio_)
print("Variance cumulée expliquée :", np.cumsum(pca.explained_variance_ratio_))
