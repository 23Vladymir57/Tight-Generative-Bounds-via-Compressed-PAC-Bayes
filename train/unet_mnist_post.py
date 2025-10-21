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
from torch.utils.data import Subset

# ======================
# FONCTIONS UTILITAIRES (inchangées)
# ======================
def get_model_params(model):
    return torch.cat([p.data.clone().detach().flatten() for p in model.parameters()]).cpu().numpy()

def set_model_params(model, params):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.from_numpy(params[offset:offset + numel]).view_as(p).to(p.device))
        offset += numel

def log_training(epoch, iteration, loss, start_time):
    param_norm = np.linalg.norm(get_model_params(model))
    print(
        f"Epoch [{epoch}/{CONFIG['epochs']}], "
        f"Iter [{iteration}], "
        f"Loss: {loss:.4f}, "
        f"Param Norm: {param_norm:.4f}, "
        f"Time: {time.time() - start_time:.2f}s"
    )

# ======================
# CONFIGURATION (inchangée)
# ======================
CONFIG = {
    "data_dir": "/home/miv09159/u/unet_fm/data",
    "pca_S_dir": "/home/miv09159/u/unet_fm/results/final_singular_values.npy",
    "pca_V_dir": "/home/miv09159/u/unet_fm/results/final_singular_vectors.npy",
    "batch_size": 128,
    "n_components": 20,
    "epochs": 10,
    "output_dir": "/home/miv09159/u/unet_fm/results_post_train",
    "learning_rate": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "log_interval": 100,
    "checkpoint_interval": 10,
    "class_id": 5,
    "train_path": "/home/miv09159/u/unet_fm/results/model_epoch_49.pt",
    "indices_path": "/home/miv09159/u/unet_fm/data/splits/train_indices.pt",
    "sigma": 0.25,
    "k": 2,
    "pca_data_path": "/home/miv09159/u/unet_fm/results/pca_data.npz",
}
os.makedirs(CONFIG["output_dir"], exist_ok=True)
device = torch.device(CONFIG["device"])

# ======================
# VÉRIFICATION DES DONNÉES (inchangée)
# ======================
print("Vérification des fichiers MNIST...")
required_files = [
    "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    "train-images-idx3-ubyte", "train-labels-idx1-ubyte"
]
data_root = "/home/miv09159/u/unet_fm/data"
raw_dir = os.path.join(data_root, "MNIST", "raw")
for filename in required_files:
    filepath = os.path.join(raw_dir, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier manquant : {filepath}. Décompresse les fichiers .gz !")
os.makedirs(os.path.join(data_root, "MNIST", "processed"), exist_ok=True)
print("Tous les fichiers MNIST sont présents.")

# ======================
# CHARGEMENT DES DONNÉES (MODIFIÉ)
# ======================
print("Chargement des données MNIST et des indices...")
trainset = datasets.MNIST(
    root=data_root,
    train=True,
    download=False,
    transform=transforms.Compose([
        transforms.ToTensor(),  # [0, 1] au lieu de [-1, 1]
    ]),
)
indices = torch.load(CONFIG["indices_path"])
subset = Subset(trainset, indices)
train_loader = torch.utils.data.DataLoader(
    subset, batch_size=CONFIG["batch_size"], shuffle=True, drop_last=True
)
print(f"Données chargées. Taille du batch : {next(iter(train_loader))[0].shape}")
print(f"Nombre d'échantillons utilisés : {len(subset)}")

# ======================
# CHARGEMENT DES DONNÉES PCA (inchangé)
# ======================
print("Chargement des données PCA depuis la première phase...")
S = np.load(CONFIG["pca_S_dir"])
U = np.load(CONFIG["pca_V_dir"])
W = U[:, -CONFIG["k"]:]

def project(x):
    y = W.T @ x
    return W @ y

# ======================
# INITIALISATION DU MODÈLE (inchangée)
# ======================
print("Initialisation du modèle U-Net et chargement des poids depuis model_epoch_49.pt...")
model = UNetModel(
    dim=(1, 28, 28),
    num_channels=32,
    num_res_blocks=1,
    num_classes=10,
    class_cond=True
).to(device)
pretrained_state_dict = torch.load(CONFIG["train_path"])
model.load_state_dict(pretrained_state_dict)
params = get_model_params(model)
noise = CONFIG["sigma"] * np.random.randn(*params.shape)
noise_proj = project(noise)
params_noisy = params + noise_proj
set_model_params(model, params_noisy)
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
FM = ConditionalFlowMatcher(sigma=0.0)
node = NeuralODE(model, solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4)

# ======================
# BOUCLE D'ENTRAÎNEMENT (MODIFIÉE)
# ======================
print("Début de l'entraînement avec projection du gradient...")
for epoch in range(CONFIG["epochs"]):
    model.train()
    epoch_loss = 0.0
    start_time = time.time()
    for i, (x1, y) in enumerate(tqdm(train_loader)):
        x1, y = x1.to(device), y.to(device)
        # Bruit initial adapté pour [0, 1]
        x0 = torch.randn_like(x1) * 0.1 + 0.5  # Bruit dans [0, 1]
        t, xt, ut = FM.sample_location_and_conditional_flow(x0, x1)
        vt = model(t, xt, y)
        loss = torch.mean((vt - ut) ** 2)
        optimizer.zero_grad()
        loss.backward()
        grad_vec = torch.cat([p.grad.data.clone().flatten() for p in model.parameters()]).cpu().numpy()
        grad_proj = project(grad_vec)
        offset = 0
        for p in model.parameters():
            numel = p.numel()
            p.grad.data.copy_(torch.from_numpy(grad_proj[offset:offset + numel]).view_as(p.grad).to(p.device))
            offset += numel
        optimizer.step()
        if i % CONFIG["log_interval"] == 0:
            log_training(epoch, i, loss.item(), start_time)
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(train_loader)
    print(f"Epoch {epoch} terminée. Loss moyenne : {avg_loss:.4f}")
    torch.save(model.state_dict(), os.path.join(CONFIG["output_dir"], f"model_epoch_{epoch}.pt"))

# ======================
# GÉNÉRATION D'IMAGES (MODIFIÉE)
# ======================
print("Génération d'images après entraînement...")
model.eval()
USE_TORCH_DIFFEQ = True
generated_class_list = torch.arange(10, device=device).repeat(10)
with torch.no_grad():
    if USE_TORCH_DIFFEQ:
        traj = torchdiffeq.odeint(
            lambda t, x: model(t, x, generated_class_list),
            torch.randn(100, 1, 28, 28, device=device) * 0.1 + 0.5,  # Bruit initial dans [0, 1]
            torch.linspace(0, 1, 2, device=device),
            atol=1e-4,
            rtol=1e-4,
            method="dopri5",
        )
    else:
        traj = node.trajectory(
            torch.randn(100, 1, 28, 28, device=device) * 0.1 + 0.5,  # Bruit initial dans [0, 1]
            t_span=torch.linspace(0, 1, 2, device=device),
        )
    traj = traj.clip(0, 1)  # Garantit [0, 1]

# ======================
# VISUALISATION (MODIFIÉE)
# ======================
print("Génération de la visualisation...")
grid = make_grid(
    traj[-1, :100].view([-1, 1, 28, 28]),  # Pas de clip(-1, 1)
    value_range=(0, 1),  # Plage mise à jour
    padding=0,
    nrow=10
)
img = ToPILImage()(grid)
plt.figure(figsize=(10, 5))
plt.imshow(img, cmap="gray")
plt.axis("off")
plt.title("Generated MNIST samples by class")
plt.savefig(os.path.join(CONFIG["output_dir"], "generated_samples.png"))
plt.close()
print(f"Entraînement terminé. Résultats sauvegardés dans {CONFIG['output_dir']}/")
