import numpy as np

# # Chemins vers les fichiers
# S_file_path = "/home/volodimir/Documents/Generalisation_modèles_gen/gen_models/unet_fm/results_test/pca_S_final.npy"
# D_file_path = "/home/volodimir/Documents/Generalisation_modèles_gen/gen_models/unet_fm/results_test/pca_D_final.npy"

# Chemins vers les fichiers
S_file_path = "/home/miv09159/u/unet_fm/results/final_singular_values.npy"
D_file_path = "/home/miv09159/u/unet_fm/results/final_singular_vectors.npy"

# Chargement des valeurs singulières et de la matrice de projection
S = np.load(S_file_path)
D = np.load(D_file_path)

# Affichage des valeurs singulières
print("Valeurs singulières:")
print("=" * 50)
for i, val in enumerate(S):
    print(f"Composante {i:2d}: {val:.8f}")
print("=" * 50)

# Affichage des statistiques de base
print(f"\nStatistiques :")
print(f"- Nombre total de composantes: {len(S)}")
print(f"- Valeur maximale: {np.max(S):.8f}")
print(f"- Valeur minimale: {np.min(S):.8f}")
print(f"- Moyenne: {np.mean(S):.8f}")
print(f"- Écart-type: {np.std(S):.8f}")

# Affichage des informations sur la matrice de projection
print(f"\nMatrice de projection D:")
print(f"- Forme: {D.shape}")
print(f"- Nombre total de paramètres: {D.shape[0]}")
print(f"- Nombre de composantes: {D.shape[1]}")
print(f"- Taille en mémoire: {D.nbytes / (1024**2):.2f} Mo")

# Variance expliquée (optionnel)
explained_variance = S**2
total_variance = np.sum(explained_variance)
print(f"\nVariance expliquée (top 5) :")
for i, val in enumerate(sorted(explained_variance, reverse=True)[:5]):
    print(f"  Composante {i}: {val/total_variance*100:.2f}%")

# Nombre de composantes pour 95% de variance
cumulative_variance = np.cumsum(explained_variance) / total_variance
n_95 = np.argmax(cumulative_variance >= 0.95) + 1
print(f"\nNombre de composantes pour 95% de variance: {n_95}")
