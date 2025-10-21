#!/usr/bin/env python3
import os
import torch
import torchdiffeq
from torchdyn.core import NeuralODE
from torchvision.utils import save_image
from tqdm import tqdm
from torchcfm.models.unet import UNetModel

# ======================
# CONFIGURATION
# ======================
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
base_model_dir = "/home/miv09159/u/unet_fm/results"  # Répertoire racine des modèles
output_root = "generated_images_epoch_9"            # Répertoire racine des images générées
os.makedirs(output_root, exist_ok=True)

# Paramètres de génération
batch_size = 1000   # Ajuste selon ta mémoire GPU
total_images = 60000
solver = "euler"    # "dopri5" pour précision, "euler" pour vitesse

# ======================
# CHARGEMENT D'UN MODÈLE
# ======================
def load_model(model_path):
    model = UNetModel(
        dim=(1, 28, 28),
        num_channels=32,
        num_res_blocks=1,
        num_classes=10,
        class_cond=True
    ).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model

# ======================
# GÉNÉRATION D'IMAGES PAR BATCHES
# ======================
def generate_images(model, model_output_dir, total_images=60000, batch_size=1000, solver="euler"):
    os.makedirs(model_output_dir, exist_ok=True)
    model.eval()

    # Répartis les classes uniformément
    classes = torch.arange(10, device=device).repeat(total_images // 10)
    classes = classes[:total_images]  # Au cas où total_images n'est pas divisible par 10

    # Boucle par batches
    for i in tqdm(range(0, total_images, batch_size), desc="Génération des images"):
        batch_classes = classes[i:i + batch_size]
        batch_noise = torch.randn(len(batch_classes), 1, 28, 28, device=device) * 0.1 + 0.5  # Bruit dans [0, 1]

        with torch.no_grad():
            if solver == "dopri5":
                def vf(t, x):
                    return model(t, x, batch_classes)
                traj = torchdiffeq.odeint(
                    vf,
                    batch_noise,
                    torch.linspace(0, 1, 2, device=device),
                    atol=1e-4,
                    rtol=1e-4,
                    method="dopri5",
                )
            else:
                class NeuralODEWithClasses(torch.nn.Module):
                    def __init__(self, model, classes):
                        super().__init__()
                        self.model = model
                        self.classes = classes

                    def forward(self, t, x, **kwargs):
                        return self.model(t, x, self.classes)

                node = NeuralODE(
                    NeuralODEWithClasses(model, batch_classes),
                    solver=solver,
                    sensitivity="adjoint",
                )
                traj = node.trajectory(batch_noise, t_span=torch.linspace(0, 1, 2, device=device))

        # Normalisation pour save_image (attend [0, 1])
        images = traj[-1].clip(0, 1)

        # Sauvegarde les images du batch
        for j, (img, cls) in enumerate(zip(images, batch_classes)):
            img_idx = i + j
            save_image(img, f"{model_output_dir}/img_{img_idx:06d}_class_{cls.item()}.png")

    print(f"✅ Génération terminée. {total_images} images sauvegardées dans {model_output_dir}/")

# ======================
# PARCOURS DES MODÈLES ET GÉNÉRATION (uniquement model_epoch_9.pt)
# ======================
def generate_for_epoch_9_models():
    # Parcourir tous les répertoires de splits
    split_dirs = [d for d in os.listdir(base_model_dir) if d.startswith("split_")]
    for split_dir in split_dirs:
        split_path = os.path.join(base_model_dir, split_dir)
        # Chercher uniquement le fichier model_epoch_9.pt
        model_file = "model_epoch_9.pt"
        if model_file in os.listdir(split_path):
            model_path = os.path.join(split_path, model_file)
            # Répertoire de sortie dédié à ce modèle
            model_output_dir = os.path.join(output_root, split_dir, "epoch_9")
            os.makedirs(model_output_dir, exist_ok=True)
            print(f"\n🔹 Génération avec le modèle: {split_dir}/{model_file}")
            print(f"   → Images sauvegardées dans: {model_output_dir}/")

            # Charger le modèle et générer les images
            model = load_model(model_path)
            generate_images(model, model_output_dir, total_images, batch_size, solver)
        else:
            print(f"\n⚠️  Modèle {model_file} non trouvé dans {split_dir}/")

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    print(f"🚀 Début de la génération de {total_images} images par modèle (uniquement epoch 9, solver: {solver}, batch: {batch_size})...")
    generate_for_epoch_9_models()
    print(f"\n🎉 Toutes les générations sont terminées. Les images sont dans {output_root}/")
