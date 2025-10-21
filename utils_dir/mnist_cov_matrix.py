from sklearn.datasets import fetch_openml
from scipy.sparse.linalg import lobpcg
import numpy as np

# Charger MNIST
X, _ = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X = X.astype(np.float64) / 255.0  # Normalisation
X = X - np.mean(X, axis=0)  # Centrage

# Calculer la matrice de covariance
n, d = X.shape
A = X.T @ X / n  # Matrice de covariance empirique (784 x 784)

# Calculer la plus petite valeur propre avec LOBPCG
# Le vecteur initial doit être une matrice 2D (d x 1)
X0 = np.random.rand(d, 1)  # Vecteur initial aléatoire (matrice 2D)
eigenvalues, _ = lobpcg(A, X0, largest=False)
lambda_min = eigenvalues[0]
print("Plus petite valeur propre de la matrice de covariance de MNIST :", lambda_min)
print("La racine carré de la plus petite valeur propre de la matrice de covariance de MNIST :", lambda_min**(0.5))
