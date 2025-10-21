#!/usr/bin/env python3
import os
import torch
import torchdiffeq
from torchdyn.core import NeuralODE
from torchvision.utils import save_image
from tqdm import tqdm

# ======================
# CONFIGURATION
# ======================
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
model_path = "/home/miv09159/u/models/cond_mnist/model_epoch_9.pt"
output_dir = "generated_30k"
os.makedirs(output_dir, exist_ok=True)
batch_size = 1000  # Ajuste selon ta mémoire GPU
total_images = 30000
solver = "euler"  # "dopri5" pour précision, "euler" pour vitesse

# ======================
# CHARGEMENT DU MODÈLE
# ======================
def load_model():
    model = UNetModel(
        dim=(1, 28, 28),
        num_channels=32,
        num_res_blocks=1,
        num_classes=10,
        class_cond=True
    ).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

# ======================
# GÉNÉRATION PAR BATCHES
# ======================
def generate_images(model, total_images, batch_size=1000, solver="euler"):
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    # Répartis les classes uniformément
    classes = torch.arange(10, device=device).repeat(total_images // 10)
    classes = classes[:total_images]  # Au cas où total_images n'est pas divisible par 10

    # Boucle par batches
    for i in tqdm(range(0, total_images, batch_size)):
        batch_classes = classes[i:i + batch_size]
        batch_noise = torch.randn(len(batch_classes), 1, 28, 28, device=device)

        with torch.no_grad():
            if solver == "dopri5":
                traj = torchdiffeq.odeint(
                    lambda t, x: model(t, x, batch_classes),
                    batch_noise,
                    torch.linspace(0, 1, 2, device=device),
                    atol=1e-4,
                    rtol=1e-4,
                    method="dopri5",
                )
            else:
                node = NeuralODE(model, solver=solver, sensitivity="adjoint", atol=1e-4, rtol=1e-4)
                traj = node.trajectory(batch_noise, t_span=torch.linspace(0, 1, 2, device=device))

        images = traj[-1].clip(-1, 1)

        # Sauvegarde les images du batch
        for j, (img, cls) in enumerate(zip(images, batch_classes)):
            img_idx = i + j
            save_image(img, f"{output_dir}/img_{img_idx:05d}_class_{cls.item()}.png")

    print(f"Génération terminée. {total_images} images sauvegardées dans {output_dir}/")

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    print("Chargement du modèle...")
    model = load_model()
    print(f"Début de la génération de {total_images} images (solver: {solver}, batch: {batch_size})...")
    generate_images(model, total_images, batch_size, solver)
