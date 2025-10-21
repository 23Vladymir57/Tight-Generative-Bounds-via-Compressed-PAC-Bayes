#!/usr/bin/env python3
import os
import time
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
from utils_dir.pca_cpu import PCA
import socket
import psutil
import gpustat

# ======================
# FONCTIONS UTILITAIRES
# ======================
def get_model_params(model):
    return torch.cat([p.data.clone().detach().flatten() for p in model.parameters()]).cpu().numpy()

def log_training(epoch, iteration, loss, pca, start_time):
    S, _ = pca.get_svd()
    param_norm = np.linalg.norm(get_model_params(model))
    top5_singular = sorted(S, reverse=True)[:5]
    top5_str = ", ".join([f"{val:.4f}" for val in top5_singular])

    # Informations système
    gpu_stats = gpustat.new_query()
    gpu_util = gpu_stats[0]['utilization.gpu']
    gpu_mem = gpu_stats[0]['memory.used'] / gpu_stats[0]['memory.total'] * 100

    print(
        f"[{socket.gethostname()}] "
        f"Epoch [{epoch}/{CONFIG['epochs']}], "
        f"Iter [{iteration}/{len(train_loader)}], "
        f"Loss: {loss:.4f}, "
        f"Param Norm: {param_norm:.4f}, "
        f"Top 5 SV: [{top5_str}], "
        f"GPU: {gpu_util:.1f}%/{gpu_mem:.1f}%, "
        f"RAM: {psutil.virtual_memory().percent}%, "
        f"Time: {time.time() - start_time:.2f}s"
    )

def plot_singular_values(pca, epoch):
    S, _ = pca.get_svd()
    plt.figure(figsize=(10, 5))
    plt.plot(S, 'o-')
    plt.title(f"Singular Values (Epoch {epoch})")
    plt.xlabel("Component Index")
    plt.ylabel("Singular Value")
    plt.savefig(os.path.join(CONFIG["output_dir"], f"singular_values_epoch_{epoch}.png"))
    plt.close()

def save_checkpoint(epoch, model, pca, optimizer):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'pca_S': pca.get_svd()[0],
        'pca_D': pca.get_svd()[1],
        'pca_mean': pca.mean,
        'pca_count': pca.count
    }
    torch.save(checkpoint, os.path.join(CONFIG["output_dir"], f"checkpoint_epoch_{epoch}.pt"))

# ======================
# CONFIGURATION POUR CLUSTER GPU
# ======================
CONFIG = {
    "batch_size": 256,  # Augmenté pour GPU
    "n_components": 20,
    "epochs": 50,      # Entraînement complet
    "output_dir": "/scratch/volodimir/unet_fm_results",  # Chemin sur le cluster
    "learning_rate": 1e-4,
    "device": "cuda",
    "log_interval": 50,
    "checkpoint_interval": 5,
    "grad_clip": 1.0,   # Gradient clipping
    "seed": 42         # Pour reproductibilité
}

# Initialisation aléatoire pour reproductibilité
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

# Création du dossier de sortie
os.makedirs(CONFIG["output_dir"], exist_ok=True)

# Configuration GPU
device = torch.device(CONFIG["device"])
print(f"Utilisation du device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
torch.cuda.empty_cache()

# ======================
# CHARGEMENT DES DONNÉES (avec workers pour accélérer)
# ======================
print("Chargement des données MNIST...")
trainset = datasets.MNIST(
    root="/scratch/volodimir/data",  # Chemin sur le cluster
    train=True,
    download=True,
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ]),
)

train_loader = torch.utils.data.DataLoader(
    trainset,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    drop_last=True,
    num_workers=4,     # Utilise plusieurs workers
    pin_memory=True    # Accélère le transfert vers GPU
)

print(f"Données chargées. Taille du batch: {next(iter(train_loader))[0].shape}")

# ======================
# INITIALISATION DU MODÈLE ET PCA
# ======================
print("Initialisation du modèle U-Net et de la PCA...")
model = UNetModel(
    dim=(1, 28, 28),
    num_channels=64,   # Augmenté pour GPU
    num_res_blocks=2,  # Plus profond
    num_classes=10,
    class_cond=True
).to(device)

pca = PCA(model, sub_dim=CONFIG["n_components"])
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
FM = ConditionalFlowMatcher(sigma=0.0)
node = NeuralODE(
    model,
    solver="dopri5",
    sensitivity="adjoint",
    atol=1e-4,
    rtol=1e-4,
    device=device
)

# ======================
# BOUCLE D'ENTRAÎNEMENT
# ======================
print("Début de l'entraînement sur GPU...")
best_loss = float('inf')

for epoch in range(CONFIG["epochs"]):
    model.train()
    epoch_loss = 0.0
    start_time = time.time()

    for i, (x1, y) in enumerate(tqdm(train_loader)):
        x1, y = x1.to(device, non_blocking=True), y.to(device, non_blocking=True)

        x0 = torch.randn_like(x1, device=device)
        t, xt, ut = FM.sample_location_and_conditional_flow(x0, x1)
        vt = model(t, xt, y)
        loss = torch.mean((vt - ut) ** 2)

        optimizer.zero_grad(set_to_none=True)  # Plus efficace
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        optimizer.step()

        # Mise à jour de la PCA
        params = get_model_params(model)
        pca.update(params)

        # Logs
        if i % CONFIG["log_interval"] == 0:
            log_training(epoch, i, loss.item(), pca, start_time)

        epoch_loss += loss.item()

    # Résultats à la fin de l'epoch
    avg_loss = epoch_loss / len(train_loader)
    print(f"Epoch {epoch} terminée. Loss moyenne: {avg_loss:.6f}, Temps: {time.time() - start_time:.2f}s")

    # Sauvegarde du checkpoint
    if epoch % CONFIG["checkpoint_interval"] == 0 or epoch == CONFIG["epochs"] - 1:
        save_checkpoint(epoch, model, pca, optimizer)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(CONFIG["output_dir"], "model_best.pt"))

    plot_singular_values(pca, epoch)

# ======================
# SAUVEGARDE FINALE
# ======================
print("Sauvegarde des résultats finaux...")
torch.save(model.state_dict(), os.path.join(CONFIG["output_dir"], "model_final.pt"))

S, D = pca.get_svd()
np.save(os.path.join(CONFIG["output_dir"], "pca_S_final.npy"), S)
np.save(os.path.join(CONFIG["output_dir"], "pca_D_final.npy"), D)
np.save(os.path.join(CONFIG["output_dir"], "pca_mean_final.npy"), pca.mean)

# ======================
# GÉNÉRATION D'IMAGES (plus d'exemples)
# ======================
print("Génération d'images après entraînement...")
model.eval()
generated_class_list = torch.arange(10, device=device).repeat(10)  # 100 images (10 par classe)

with torch.no_grad():
    traj = torchdiffeq.odeint(
        lambda t, x: model(t, x, generated_class_list),
        torch.randn(100, 1, 28, 28, device=device),
        torch.linspace(0, 1, 2, device=device),
        method="dopri5",
        options={'step_size': 0.1}  # Contrôle plus fin
    )

# Sauvegarde des images générées
grid = make_grid(traj[-1].clip(-1, 1), nrow=10, value_range=(-1, 1), padding=0)
ToPILImage()(grid).save(os.path.join(CONFIG["output_dir"], "generated_samples.png"))

# Sauvegarde par classe
os.makedirs(os.path.join(CONFIG["output_dir"], "by_class"), exist_ok=True)
for cls in range(10):
    cls_images = traj[-1][generated_class_list == cls]
    cls_grid = make_grid(cls_images, nrow=10, value_range=(-1, 1), padding=0)
    ToPILImage()(cls_grid).save(os.path.join(CONFIG["output_dir"], "by_class", f"class_{cls}.png"))

print(f"\nEntraînement terminé avec succès!")
print(f"Meilleure loss: {best_loss:.6f}")
print(f"Résultats sauvegardés dans {CONFIG['output_dir']}/")
print("Contenu du dossier:")
print(os.listdir(CONFIG["output_dir"]))
