#!/usr/bin/env python3
import os
import re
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

# Répertoires des modèles
base_model_dir = "/home/miv09159/u/unet_fm/results"  # Modèles pré-entraînés
post_train_model_dir = "/home/miv09159/u/unet_fm/results_post_train"  # Modèles post-entraînés
output_root = "generated_images_matching_mnist"  # Répertoire de sortie
os.makedirs(output_root, exist_ok=True)

# Paramètres de génération
batch_size = 1000  # Taille des lots (ajuste selon ta mémoire GPU)
solver = "euler"   # "euler" (rapide) ou "dopri5" (précis mais lent)

# ======================
# FONCTIONS UTILITAIRES
# ======================

def load_model(model_path):
    """Charge un modèle U-Net depuis un fichier .pt."""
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

def generate_images(model, model_output_dir, total_images, batch_size=1000, solver="euler", split_type="train"):
    """Génère des images synthétiques et les sauvegarde dans model_output_dir."""
    os.makedirs(model_output_dir, exist_ok=True)
    model.eval()

    # Répartis les classes uniformément
    classes = torch.arange(10, device=device).repeat(total_images // 10)
    classes = classes[:total_images]  # Au cas où total_images n'est pas divisible par 10

    # Génération par batches
    for i in tqdm(range(0, total_images, batch_size), desc=f"Génération ({split_type}, {total_images} images)"):
        batch_classes = classes[i:i + batch_size]
        batch_noise = torch.randn(len(batch_classes), 1, 28, 28, device=device) * 0.1 + 0.5  # Bruit initial

        with torch.no_grad():
            if solver == "dopri5":
                def vf(t, x, args=None):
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

                    def forward(self, t, x, args=None):  # Ajout de args=None
                        return self.model(t, x, self.classes)

                node = NeuralODE(
                    NeuralODEWithClasses(model, batch_classes),
                    solver=solver,
                    sensitivity="adjoint",
                )
                traj = node.trajectory(batch_noise, t_span=torch.linspace(0, 1, 2, device=device))

        # Normalisation et sauvegarde
        images = traj[-1].clip(0, 1)
        for j, (img, cls) in enumerate(zip(images, batch_classes)):
            img_idx = i + j
            save_image(img, f"{model_output_dir}/img_{img_idx:06d}_class_{cls.item()}.png")

    print(f"✅ {total_images} images ({split_type}) sauvegardées dans {model_output_dir}/")

def extract_split_sizes(model_name):
    """Extrait les tailles d'entraînement/validation à partir du nom du modèle.
    Exemple: "split_50_50_2000" -> train_size=1000, val_size=10000.
    """
    match = re.match(r"split_(\d+)_(\d+)_(\d+)(?:_k\d+)?", model_name)
    if not match:
        raise ValueError(f"Nom de modèle invalide: {model_name}. Format attendu: split_X_Y_Z[_kK]")
    train_ratio = int(match.group(1))
    val_ratio = int(match.group(2))
    total_size = int(match.group(3))
    train_size = int((train_ratio / 100) * total_size)
    val_size = 10000  # MNIST a toujours 10000 images de validation
    return train_size, val_size

# ======================
# GÉNÉRATION POUR LES MODÈLES PRÉ-ENTRAÎNÉS
# ======================

def generate_for_initial_models():
    """Génère des images pour tous les modèles pré-entraînés (final_model.pt)."""
    split_dirs = [d for d in os.listdir(base_model_dir) if d.startswith("split_")]
    for split_dir in split_dirs:
        model_file = "final_model.pt"
        model_path = os.path.join(base_model_dir, split_dir, model_file)
        if not os.path.exists(model_path):
            print(f"⚠️ Modèle manquant: {model_path}")
            continue

        train_size, val_size = extract_split_sizes(split_dir)
        print(f"\n🔹 Modèle: {split_dir}/{model_file}")
        print(f"   - Train: {train_size} images (ratio {split_dir.split('_')[0]}% de {split_dir.split('_')[-1]})")
        print(f"   - Val: {val_size} images (toujours 10000 pour MNIST)")

        model = load_model(model_path)

        # Génération des images d'entraînement
        train_output_dir = os.path.join(output_root, split_dir, "train")
        generate_images(model, train_output_dir, total_images=train_size, split_type="train")

        # Génération des images de validation
        val_output_dir = os.path.join(output_root, split_dir, "val")
        generate_images(model, val_output_dir, total_images=val_size, split_type="val")

# ======================
# GÉNÉRATION POUR LES MODÈLES POST-ENTRAÎNÉS
# ======================

def generate_for_post_train_models():
    """Génère des images pour tous les modèles post-entraînés (final_model.pt)."""
    for k_dir in os.listdir(post_train_model_dir):
        k_path = os.path.join(post_train_model_dir, k_dir)
        if not os.path.isdir(k_path):
            continue

        split_k = k_dir.split("/")[-1]  # Ex: "split_50_50_2000_k2"
        split_name = split_k.split("_k")[0]  # Ex: "split_50_50_2000"
        model_file = "final_model.pt"
        model_path = os.path.join(k_path, model_file)
        if not os.path.exists(model_path):
            print(f"⚠️ Modèle manquant: {model_path}")
            continue

        train_size, val_size = extract_split_sizes(split_name)
        k_value = split_k.split("_k")[1]  # Ex: "2" dans "split_50_50_2000_k2"

        print(f"\n🔹 Modèle post-entraîné: {split_k}/{model_file} (k={k_value})")
        print(f"   - Train: {train_size} images")
        print(f"   - Val: {val_size} images")

        model = load_model(model_path)

        # Génération des images d'entraînement
        train_output_dir = os.path.join(output_root, f"{split_k}", "train")
        generate_images(model, train_output_dir, total_images=train_size, split_type="train")

        # Génération des images de validation
        val_output_dir = os.path.join(output_root, f"{split_k}", "val")
        generate_images(model, val_output_dir, total_images=val_size, split_type="val")

# ======================
# POINT D'ENTRÉE
# ======================

if __name__ == "__main__":
    print(f"🚀 Début de la génération d'images (solver={solver}, batch_size={batch_size})")
    print(f"   - Modèles pré-entraînés: {base_model_dir}")
    print(f"   - Modèles post-entraînés: {post_train_model_dir}")
    print(f"   - Sortie: {output_root}/")

    # Génération pour les modèles pré-entraînés
    generate_for_initial_models()

    # Génération pour les modèles post-entraînés
    generate_for_post_train_models()

    print(f"\n🎉 Toutes les images ont été générées dans {output_root}/")
