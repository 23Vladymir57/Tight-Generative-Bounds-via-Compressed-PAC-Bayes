#!/usr/bin/env python3
import os
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchdiffeq
from torchdyn.core import NeuralODE
from torchvision import datasets, transforms
from torchvision.transforms import ToPILImage
from torchvision.utils import make_grid
from tqdm import tqdm
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchcfm.models.unet import UNetModel
from torch.utils.data import Subset, ConcatDataset

# ======================
# FONCTIONS UTILITAIRES
# ======================
def get_model_params(model):
    return torch.cat([p.data.clone().detach().flatten() for p in model.parameters()]).cpu().numpy()

def set_model_params(model, params):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.from_numpy(params[offset:offset + numel]).view_as(p).to(p.device))
        offset += numel

def project(x, W, S_k):
    y = W.T @ x
    return W @ y

def log_training(epoch, iteration, loss, start_time, param_norm=None, total_epochs=None):
    if total_epochs is not None:
        epoch_str = f"{epoch}/{total_epochs}"
    else:
        epoch_str = f"{epoch}"
    print(
        f"Epoch {epoch_str}, "
        f"Iter {iteration}, "
        f"Loss: {loss:.4f}, "
        f"Param Norm: {param_norm:.4f if param_norm is not None else 'N/A'}, "
        f"Time: {time.time() - start_time:.2f}s"
    )

def load_pca_data(pca_S_path, pca_V_path):
    if not os.path.exists(pca_S_path) or not os.path.exists(pca_V_path):
        raise FileNotFoundError(f"Fichiers PCA manquants: {pca_S_path} ou {pca_V_path}")
    S = np.load(pca_S_path)
    U = np.load(pca_V_path)
    return S, U

def load_indices(indices_path):
    if not os.path.exists(indices_path):
        raise FileNotFoundError(f"Fichier d'indices manquant: {indices_path}")
    return torch.load(indices_path, weights_only=False)

def load_model(pretrained_path, device):
    model = UNetModel(
        dim=(1, 28, 28),
        num_channels=32,
        num_res_blocks=1,
        num_classes=10,
        class_cond=True
    ).to(device)
    pretrained_state_dict = torch.load(pretrained_path, weights_only=True)
    model.load_state_dict(pretrained_state_dict)
    return model

def load_data(data_root, set_a, set_b, batch_size):
    trainset = datasets.MNIST(
        root=data_root,
        train=True,
        download=False,
        transform=transforms.Compose([transforms.ToTensor()]),
    )
    combined_subset = ConcatDataset([Subset(trainset, set_a), Subset(trainset, set_b)])
    return torch.utils.data.DataLoader(
        combined_subset, batch_size=batch_size, shuffle=True, drop_last=True
    )

def add_projected_noise(model, W, S_k, sigma):
    params = get_model_params(model)
    noise = sigma * np.random.randn(*params.shape)
    noise_proj = project(noise, W, S_k)
    params_noisy = params + noise_proj
    set_model_params(model, params_noisy)

def train_epoch(model, train_loader, optimizer, FM, W, S_k, device, log_interval, total_epochs, epoch):
    model.train()
    epoch_loss = 0.0
    start_time = time.time()
    for i, (x1, y) in enumerate(tqdm(train_loader)):
        x1, y = x1.to(device), y.to(device)
        x0 = torch.randn_like(x1) * 0.1 + 0.5
        t, xt, ut = FM.sample_location_and_conditional_flow(x0, x1)
        vt = model(t, xt, y)
        loss = torch.mean((vt - ut) ** 2)
        optimizer.zero_grad()
        loss.backward()
        # Projection du gradient
        grad_vec = torch.cat([p.grad.data.clone().flatten() for p in model.parameters()]).cpu().numpy()
        grad_proj = project(grad_vec, W, S_k)
        offset = 0
        for p in model.parameters():
            numel = p.numel()
            p.grad.data.copy_(torch.from_numpy(grad_proj[offset:offset + numel]).view_as(p.grad).to(p.device))
            offset += numel
        optimizer.step()
        if i % log_interval == 0:
            log_training(epoch, i, loss.item(), start_time, np.linalg.norm(get_model_params(model)), total_epochs)
        epoch_loss += loss.item()
    return epoch_loss / len(train_loader)

def generate_images(model, device, output_path):
    model.eval()
    generated_class_list = torch.arange(10, device=device).repeat(10)
    with torch.no_grad():
        traj = torchdiffeq.odeint(
            lambda t, x: model(t, x, generated_class_list),
            torch.randn(100, 1, 28, 28, device=device) * 0.1 + 0.5,
            torch.linspace(0, 1, 2, device=device),
            atol=1e-4,
            rtol=1e-4,
            method="dopri5",
        )
        traj = traj.clip(0, 1)
    grid = make_grid(traj[-1, :100].view([-1, 1, 28, 28]), value_range=(0, 1), padding=0, nrow=10)
    img = ToPILImage()(grid)
    plt.figure(figsize=(10, 5))
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.title("Generated MNIST samples by class")
    plt.savefig(output_path)
    plt.close()

# ======================
# CONFIGURATION GLOBALE
# ======================
BASE_CONFIG = {
    "data_dir": "/home/miv09159/u/unet_fm/data",
    "pca_S_dir": "/home/miv09159/u/unet_fm/results/{split_dir}/final_singular_values.npy",
    "pca_V_dir": "/home/miv09159/u/unet_fm/results/{split_dir}/final_singular_vectors.npy",
    "batch_size": 128,
    "learning_rate": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "log_interval": 100,
    "sigma": 1.0,
}

# ======================
# ARGUMENTS EN LIGNE DE COMMANDE
# ======================
parser = argparse.ArgumentParser(description="Post-entraînement d'un modèle U-Net avec projection de gradient.")
parser.add_argument("--split_name", type=str, required=True, choices=["50_50", "80_20"], help="Nom du split (50_50 ou 80_20)")
parser.add_argument("--pair_size", type=int, required=True, choices=[2000, 5000, 10000, 30000], help="Taille du pair size")
parser.add_argument("--k", type=int, required=True, choices=[2, 5, 10, 20], help="Valeur de k pour la projection")
parser.add_argument("--epochs", type=int, default=10, help="Nombre d'époques")
args = parser.parse_args()

# ======================
# VÉRIFICATION DES DONNÉES MNIST
# ======================
print("Vérification des fichiers MNIST...")
required_files = [
    "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    "train-images-idx3-ubyte", "train-labels-idx1-ubyte"
]
data_root = BASE_CONFIG["data_dir"]
raw_dir = os.path.join(data_root, "MNIST", "raw")
for filename in required_files:
    filepath = os.path.join(raw_dir, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier manquant : {filepath}. Décompresse les fichiers .gz !")
os.makedirs(os.path.join(data_root, "MNIST", "processed"), exist_ok=True)
print("Tous les fichiers MNIST sont présents.")

# ======================
# CONFIGURATION SPÉCIFIQUE
# ======================
split_dir = f"split_{args.split_name}_{args.pair_size}"
output_dir = f"/home/miv09159/u/unet_fm/results_post_train/{split_dir}/k_{args.k}"
os.makedirs(output_dir, exist_ok=True)
pca_S_path = BASE_CONFIG["pca_S_dir"].format(split_dir=split_dir)
pca_V_path = BASE_CONFIG["pca_V_dir"].format(split_dir=split_dir)
indices_path = f"/home/miv09159/u/unet_fm/data/splits/{args.split_name}/train_val_{args.pair_size}.pt"
pretrained_path = f"/home/miv09159/u/unet_fm/results/{split_dir}/model_epoch_9.pt"

# ======================
# CHARGEMENT DES DONNÉES ET DU MODÈLE
# ======================
print(f"\n=== Début du post-entraînement pour {split_dir}, k={args.k} ===")
S, U = load_pca_data(pca_S_path, pca_V_path)
W = U[:, -args.k:]
S_k = S[-args.k:]
indices = load_indices(indices_path)
set_a, set_b = indices[0]
train_loader = load_data(data_root, set_a, set_b, BASE_CONFIG["batch_size"])
model = load_model(pretrained_path, BASE_CONFIG["device"])
add_projected_noise(model, W, S_k, BASE_CONFIG["sigma"])

# ======================
# INITIALISATION DE L'OPTIMISEUR ET DU FLOW MATCHER
# ======================
optimizer = torch.optim.Adam(model.parameters(), lr=BASE_CONFIG["learning_rate"])
FM = ConditionalFlowMatcher(sigma=0.0)
node = NeuralODE(model, solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4)

# ======================
# BOUCLE D'ENTRAÎNEMENT
# ======================
print("Début du post-entraînement avec projection du gradient...")
for epoch in range(args.epochs):
    avg_loss = train_epoch(model, train_loader, optimizer, FM, W, S_k, BASE_CONFIG["device"], BASE_CONFIG["log_interval"], args.epochs, epoch)
    print(f"Epoch {epoch}/{args.epochs} terminée. Loss moyenne : {avg_loss:.4f}")

# ======================
# SAUVEGARDE DU MODÈLE FINAL
# ======================
final_model_path = os.path.join(output_dir, "model_final.pt")
torch.save(model.state_dict(), final_model_path)
print(f"Modèle final sauvegardé dans {final_model_path}")

# ======================
# GÉNÉRATION D'IMAGES
# ======================
print("Génération d'images après post-entraînement...")
generate_images(model, BASE_CONFIG["device"], os.path.join(output_dir, "generated_samples.png"))
print(f"Post-entraînement terminé pour {split_dir}, k={args.k}. Résultats sauvegardés dans {output_dir}/")
