import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import multivariate_normal

# Paramètres du sous-espace 2D incliné (plan dans R^3)
np.random.seed(42)
mean_subspace = np.array([0, 0, 0])
# Base du sous-espace (inclinée pour meilleure visualisation)
W = np.array([[1, 0.5], [-0.5, 1], [0, 0.3]])  # Base inclinée
W, _ = np.linalg.qr(W)  # Orthonormalisation

# Centres des gaussiennes DANS LE SOUS-ESPACE (coordonnées 2D)
center_pi_2d = np.array([-1.0, 0.0])   # Centre de π (rouge)
center_eta_2d = np.array([0.8, 0.0])    # Centre de η (bleu)

# Conversion en coordonnées 3D
center_pi = mean_subspace + W @ center_pi_2d
center_eta = mean_subspace + W @ center_eta_2d

# Point δ_θ̂ proche de η mais hors du sous-espace (plus proche)
theta_hat = center_eta + W @ np.array([0.05, 0.05]) + np.array([0, 0, 0.3])

# Paramètres des gaussiennes
sigma = 0.4
cov = sigma**2 * np.eye(2)

# Calcul des distances
kl_divergence = 0.5 * np.sum((center_pi_2d - center_eta_2d)**2) / sigma**2
w2_distance = np.linalg.norm(theta_hat - center_eta)

# Génération de la grille
x = np.linspace(-2.5, 2.5, 100)
y = np.linspace(-2.5, 2.5, 100)
X, Y = np.meshgrid(x, y)
grid_2d = np.stack([X.ravel(), Y.ravel()], axis=1)
points_3d = mean_subspace + grid_2d @ W.T

# Densités des gaussiennes
Z_pi = multivariate_normal.pdf(grid_2d, mean=center_pi_2d, cov=cov).reshape(X.shape)
Z_eta = multivariate_normal.pdf(grid_2d, mean=center_eta_2d, cov=cov).reshape(X.shape)

# Création du plot 3D
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

# Plot du sous-espace C (plan incliné avec grille)
ax.plot_surface(X, Y, np.zeros_like(X), color='lightgray', alpha=0.2)
for i in np.linspace(-2.5, 2.5, 11):
    ax.plot([-2.5, 2.5], [i, i], [0, 0], color='gray', alpha=0.2, linewidth=0.5)
    ax.plot([i, i], [-2.5, 2.5], [0, 0], color='gray', alpha=0.2, linewidth=0.5)

# Contours des gaussiennes (projetés dans C)
ax.contourf(X, Y, Z_pi, zdir='z', offset=0, cmap='Reds', alpha=0.4, levels=20)
ax.contourf(X, Y, Z_eta, zdir='z', offset=0, cmap='Blues', alpha=0.4, levels=20)

# Centres des gaussiennes (points 3D)
ax.scatter(*center_pi, color='red', s=100, label=r'Centre de $\pi$', edgecolor='k')
ax.scatter(*center_eta, color='blue', s=100, label=r'Centre de $\eta$', edgecolor='k')

# Point δ_θ̂ (vert, hors de C mais proche de η)
ax.scatter(*theta_hat, color='green', s=100, label=r'$\delta_{\hat{\theta}}$', edgecolor='k')

# Lignes pour les distances
ax.plot([center_pi[0], center_eta[0]],
        [center_pi[1], center_eta[1]],
        [center_pi[2], center_eta[2]], 'k--', linewidth=1.5,
        label=f'KL: {kl_divergence:.2f}')
ax.plot([theta_hat[0], center_eta[0]],
        [theta_hat[1], center_eta[1]],
        [theta_hat[2], center_eta[2]], 'k:', linewidth=1.5,
        label=f'$W_2$: {w2_distance:.2f}')

# Projection de δ_θ̂ sur C
theta_hat_proj = mean_subspace + W @ W.T @ (theta_hat - mean_subspace)
ax.plot([theta_hat[0], theta_hat_proj[0]],
        [theta_hat[1], theta_hat_proj[1]],
        [theta_hat[2], theta_hat_proj[2]], 'k:', alpha=0.5)

# Annotations
ax.text(*center_pi, s=r'$\pi$', fontsize=12, color='red', verticalalignment='bottom')
ax.text(*center_eta, s=r'$\eta$', fontsize=12, color='blue', verticalalignment='bottom')
ax.text(*theta_hat, s=r'$\delta_{\hat{\theta}}$', fontsize=12, color='green', verticalalignment='bottom')
ax.text(1.5, 1.5, 0, s=r'$C$', fontsize=14, color='black', weight='bold')

# Configuration de la vue
ax.set_xlabel('X', fontsize=12)
ax.set_ylabel('Y', fontsize=12)
ax.set_zlabel('Z', fontsize=12)
ax.set_title('Sous-espace $C$ avec distributions $\pi$ (rouge) et $\eta$ (bleu)', fontsize=14)
ax.legend(fontsize=12)
ax.view_init(elev=20, azim=-30)  # Angle optimisé pour voir l'inclinaison

plt.tight_layout()
plt.show()
