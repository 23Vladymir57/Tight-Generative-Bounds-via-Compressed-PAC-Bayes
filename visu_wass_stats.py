import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

# Configuration des couleurs
COLORS = {
    "train": "#3457D5",   # Bleu
    "val": "#FFE135",     # Jaune
    "diff": "#17B169",    # Vert
    "background": "#f5f5f5"
}

# Configuration du style
plt.rcParams.update({
    'font.size': 12,
    'axes.facecolor': COLORS["background"],
    'figure.facecolor': COLORS["background"],
})

# Chemins des fichiers
DATA_DIR = "/home/miv09159/u/unet_fm/results/wasserstein_stats"
OUTPUT_DIR = os.path.join(DATA_DIR, "analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Chargement des données
try:
    train_stats = np.load(os.path.join(DATA_DIR, "train_stats.npy"))
    val_stats = np.load(os.path.join(DATA_DIR, "val_stats.npy"))

    # Calcul des différences (Val - Train)
    differences = np.array(val_stats) - np.array(train_stats)

except FileNotFoundError as e:
    print(f"❌ Erreur: {e}")
    print("Vérifiez que les fichiers existent dans:", DATA_DIR)
    exit()

# Vérification des tailles
if len(train_stats) != len(val_stats):
    print("❌ Erreur: Les tableaux train_stats et val_stats n'ont pas la même taille!")
    exit()

n_perturbations = len(train_stats)
print(f"📊 Données chargées: {n_perturbations} perturbations")

# ======================
# 1. Boxplot comparatif Train vs Validation
# ======================
plt.figure(figsize=(8, 6))
boxplot_data = [train_stats, val_stats]
box = plt.boxplot(boxplot_data, patch_artist=True, widths=0.6)

# Colorier les boxplots
for patch, color in zip(box['boxes'], [COLORS["train"], COLORS["val"]]):
    patch.set_facecolor(color)

# Personnalisation des autres éléments
for element in ['whiskers', 'caps', 'medians']:
    plt.setp(box[element], color='black')

plt.xticks([1, 2],
           [r'$\mathbb{E}_{\theta\sim Q}[\hat{R}(S_\mathrm{train},\mathrm{G}_\theta)]$',
            r'$\mathbb{E}_{\theta\sim Q}[\hat{R}(S_\mathrm{val},\mathrm{G}_\theta)]$'],
           fontsize=22)  # Tu peux ajuster la taille de police si nécessaire
plt.title("Expected Risk Estimation: Empirical and Population Distributions")
plt.ylabel("Distance de Wasserstein")

# Ajouter les moyennes en légende
plt.plot([], [], color=COLORS["train"], label=f'Train (μ={np.mean(train_stats):.3f})')
plt.plot([], [], color=COLORS["val"], label=f'Validation (μ={np.mean(val_stats):.3f})')
plt.legend()

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "boxplot_comparison.png"), dpi=300, bbox_inches='tight')
plt.close()

# ======================
# 2. Boxplot des différences (Validation - Train)
# ======================
plt.figure(figsize=(8, 6))
box = plt.boxplot([differences], patch_artist=True, widths=0.6)

# Colorier le boxplot
for patch in box['boxes']:
    patch.set_facecolor(COLORS["diff"])

# Personnalisation des autres éléments
for element in ['whiskers', 'caps', 'medians']:
    plt.setp(box[element], color='black')

plt.xticks([1], [r'$\approx\Delta_{S_\mathrm{train}}(\mathrm{G}_\theta)$'],
           fontsize=22)
plt.title("Expected generalization gap estimation")
plt.ylabel("Différence")

# Ajouter la moyenne en légende
plt.axhline(y=0, color='black', linestyle=':', linewidth=1, alpha=0.5)
plt.axhline(y=np.mean(differences), color=COLORS["diff"], linestyle='--', linewidth=1.5,
            label=f'Gap: (μ={np.mean(differences):.3f})')
plt.legend()

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "boxplot_differences.png"), dpi=300, bbox_inches='tight')
plt.close()

# ======================
# Statistiques textuelles
# ======================
print(f"\n📊 STATISTIQUES RÉCAPITULATIVES")
print(f"Train: μ={np.mean(train_stats):.4f}, σ={np.std(train_stats):.4f}")
print(f"Validation: μ={np.mean(val_stats):.4f}, σ={np.std(val_stats):.4f}")
print(f"Différence (Val-Train): μ={np.mean(differences):.4f}, σ={np.std(differences):.4f}")

# Test de Student
t_stat, p_value = stats.ttest_ind(train_stats, val_stats)
print(f"\n🧪 Test de Student:")
print(f"   t-statistique: {t_stat:.3f}")
print(f"   p-value: {p_value:.4f}")
print(f"   Conclusion: {'Différence significative (p < 0.05)' if p_value < 0.05 else 'Pas de différence significative'}")

print(f"\n🎨 Figures sauvegardées dans {OUTPUT_DIR}/")
