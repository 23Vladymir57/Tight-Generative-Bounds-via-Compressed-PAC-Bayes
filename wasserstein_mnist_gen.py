import torch
import numpy as np
import ot
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from collections import Counter
from torchcfm.models.unet import UNetModel
import torchdiffeq
import os
import warnings
from tqdm import tqdm

# Configurer les warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Couleurs personnalisées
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

# ======================
# CONFIGURATION
# ======================
CONFIG = {
    "data_dir": "./data",
    "train_indices_path": "/home/miv09159/u/unet_fm/data/splits/train_indices.pt",
    "model_path": "/home/miv09159/u/unet_fm/results_post_train/model_epoch_9.pt",
    "pca_V_dir": "/home/miv09159/u/unet_fm/results/final_singular_vectors.npy",
    "k": 2,
    "output_dir": "/home/miv09159/u/unet_fm/results/wasserstein_stats",
    "n_perturbations": 100,  # Nombre de perturbations
    "sigma": 0.25,
    "sample_size": 100,    # Taille des échantillons
    "reg": 1.0, # Régularisation Sinkhorn
    "wass": 10,            
    "debug": False,         # Désactive les logs de debug
}
os.makedirs(CONFIG["output_dir"], exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ======================
# 1. CHARGEMENT DES DONNÉES
# ======================
print("📂 Chargement des données...")
train_dataset = datasets.MNIST(root=CONFIG["data_dir"], train=True, download=True, transform=transforms.ToTensor())
train_indices = torch.load(CONFIG["train_indices_path"], weights_only=True)
val_dataset = datasets.MNIST(root=CONFIG["data_dir"], train=False, download=True, transform=transforms.ToTensor())
val_indices = list(range(min(1000, len(val_dataset))))  # Limite à 1000 échantillons

# ======================
# 2. MODÈLE ET PCA
# ======================
model = UNetModel(dim=(1, 28, 28), num_channels=32, num_res_blocks=1, num_classes=10, class_cond=True).to(device)
model.load_state_dict(torch.load(CONFIG["model_path"], weights_only=True))
model.eval()
initial_params = torch.cat([p.data.clone().flatten() for p in model.parameters()]).cpu().numpy()
U = np.load(CONFIG["pca_V_dir"])
W = U[:, -CONFIG["k"]:]

def project(x):
    return W @ (W.T @ x)

def set_model_params(model, params):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.from_numpy(params[offset:offset + numel]).view_as(p).to(device))
        offset += numel

def sample_balanced(labels, dataset, indices, sample_size):
    classes = np.unique([dataset[i][1] for i in indices])
    n_per_class = {}
    for cls in classes:
        cls_indices = [i for i in indices if dataset[i][1] == cls]
        n_per_class[cls] = min(sample_size // len(classes), len(cls_indices))
    sampled_indices = []
    for cls, n in n_per_class.items():
        sampled_indices.extend(np.random.choice([i for i in indices if dataset[i][1] == cls], n, replace=False))
    return np.array(sampled_indices)

def generate_images(model, n_per_class):
    images = []
    for cls, n in n_per_class.items():
        with torch.no_grad():
            z = torch.randn(n, 1, 28, 28, device=device) * 0.1 + 0.5
            traj = torchdiffeq.odeint(
                lambda t, x: model(t, x, torch.full((n,), cls, device=device)),
                z,
                torch.linspace(0, 1, 2, device=device),
                method="euler",
            )
            images.append(traj[-1].cpu().view(n, -1).numpy().clip(0, 1))
    return np.concatenate(images) if images else np.zeros((0, 784))

def compute_wasserstein(dataset, labels, indices, model, reg):
    try:
        sampled_indices = sample_balanced(labels, dataset, indices, CONFIG["sample_size"])
        if len(sampled_indices) == 0:
            return np.nan
        real_images = torch.stack([dataset[i][0] for i in sampled_indices]).view(-1, 784).numpy() / 255.0
        n_per_class = Counter([dataset[i][1] for i in sampled_indices])
        generated_images = generate_images(model, n_per_class)
        if len(generated_images) == 0 or len(real_images) == 0:
            return np.nan
        M = ot.dist(real_images[:100], generated_images[:100])
        M = np.clip(M, 1e-6, 1e6)
        result = ot.sinkhorn2([], [], M, reg=reg)
        return result[0] if isinstance(result, (tuple, list)) else result
    except:
        return np.nan

# ======================
# 3. BOUCLE PRINCIPALE
# ======================
print(f"🔄 Calcul des distances pour {CONFIG['n_perturbations']} perturbations...")
train_stats = []
val_stats = []

for i in tqdm(range(CONFIG['n_perturbations']), desc="Perturbations"):
    noise = np.random.randn(len(initial_params)) * np.sqrt(CONFIG["sigma"])
    perturbed_params = initial_params + project(noise)
    set_model_params(model, perturbed_params)
    mean_train = 0
    mean_val = 0 
    for j in range(CONFIG["wass"]):
        mean_train += 0.1*compute_wasserstein(train_dataset, [train_dataset[i][1] for i in train_indices], train_indices, model, CONFIG["reg"])
        mean_val   += 0.1*compute_wasserstein(val_dataset, [val_dataset[i][1] for i in val_indices], val_indices, model, CONFIG["reg"])
    if not np.isnan(mean_train):
        train_stats.append(mean_train)
    if not np.isnan(mean_val):
        val_stats.append(mean_val)

# ======================
# 4. VISUALISATIONS 
# ======================
plt.figure(figsize=(15, 5))

# Fonction pour créer un nuage de points avec jitter
def jittered_scatter(y_data, color, ax, title, ylabel, mean_value):
    x_jitter = np.random.normal(0, 0.1, size=len(y_data))
    ax.scatter(x_jitter, y_data, color=color, alpha=0.7, s=50)
    ax.axhline(y=mean_value, color=color, linestyle='--', linewidth=2, label=f'Moyenne: {mean_value:.3f}')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xticks([])  # Cache l'axe X

# Nuage de points pour Train
ax1 = plt.subplot(1, 3, 1)
jittered_scatter(train_stats, COLORS["train"], ax1, "Distances de Wasserstein (Train)", "Distance", np.mean(train_stats))

# Nuage de points pour Val
ax2 = plt.subplot(1, 3, 2)
jittered_scatter(val_stats, COLORS["val"], ax2, "Distances de Wasserstein (Validation)", "Distance", np.mean(val_stats))

# Nuage de points pour la différence (Val - Train)
ax3 = plt.subplot(1, 3, 3)
differences = [v - t for t, v in zip(train_stats, val_stats)]
jittered_scatter(differences, COLORS["diff"], ax3, "Différence (Validation - Train)", "Différence", np.mean(differences))
ax3.axhline(y=0, color='black', linestyle=':', linewidth=1, alpha=0.5)  # Ligne à y=0

plt.tight_layout()
plt.savefig(os.path.join(CONFIG["output_dir"], "wasserstein_results.png"), dpi=300, bbox_inches='tight')
plt.close()

# ======================
# 5. STATISTIQUES TEXTUELLES
# ======================
print("\n📊=== RÉSULTATS ===")
print(f"Train (n={len(train_stats)}):")
print(f"  Moyenne: {np.mean(train_stats):.4f}")
print(f"  Écart-type: {np.std(train_stats):.4f}")
print(f"  Min/Max: {np.min(train_stats):.4f} / {np.max(train_stats):.4f}")

print(f"\nValidation (n={len(val_stats)}):")
print(f"  Moyenne: {np.mean(val_stats):.4f}")
print(f"  Écart-type: {np.std(val_stats):.4f}")
print(f"  Min/Max: {np.min(val_stats):.4f} / {np.max(val_stats):.4f}")

print(f"\nDifférence (Val - Train):")
print(f"  Moyenne: {np.mean(differences):.4f}")
print(f"  Écart-type: {np.std(differences):.4f}")
print(f"  Min/Max: {np.min(differences):.4f} / {np.max(differences):.4f}")

# Sauvegarde des données
np.save(os.path.join(CONFIG["output_dir"], "train_stats.npy"), train_stats)
np.save(os.path.join(CONFIG["output_dir"], "val_stats.npy"), val_stats)
np.save(os.path.join(CONFIG["output_dir"], "differences.npy"), differences)
