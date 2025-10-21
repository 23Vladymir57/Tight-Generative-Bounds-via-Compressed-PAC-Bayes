#!/usr/bin/env python3
import os
import torch
import numpy as np
import pandas as pd
import ot  # Pour la distance de Wasserstein
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset,  Subset
from PIL import Image
from tqdm import tqdm

# =============================================
# 1. Configuration
# =============================================
CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "mnist_root": "./data",
    "splits_root": "/home/miv09159/u/unet_fm/data/splits",
    "generated_root": "/home/miv09159/u/unet_fm/generated_images_matching_mnist_post_train",
    "output_csv": "/home/miv09159/u/unet_fm/results_comparison/wasserstein_pixels_full_results.csv",
    "batch_size": 128,  # Taille des lots pour le chargement (ajustable selon ta mémoire)
    "random_seed": 42,
    "debug": True,
}

# =============================================
# 2. Définition des datasets (inchangé)
# =============================================
class GeneratedImageDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.image_paths = sorted([
            os.path.join(self.root_dir, f)
            for f in os.listdir(self.root_dir)
            if f.endswith('.png')
        ])
        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('L')
        return self.transform(img), 0

# =============================================
# 3. Fonctions utilitaires modifiées
# =============================================
def load_split_indices(split_name, pair_size):
    filepath = os.path.join(CONFIG["splits_root"], split_name, f"train_val_{pair_size}.pt")
    pairs = torch.load(filepath, weights_only=True)
    set_a, _ = pairs[0]
    return set_a

def compute_all_pixels(dataloader):
    """Extrait TOUS les pixels d'un DataLoader et les aplatit en vecteurs 1D."""
    pixels = []
    for x, _ in dataloader:
        pixels.append(x.cpu().numpy().reshape(x.size(0), -1))
    return np.concatenate(pixels, axis=0)

def calculate_wasserstein(pixels_real, pixels_gen):
    """Calcule la distance de Wasserstein entre deux ensembles de pixels aplatis (784D)."""
    n_real, n_gen = pixels_real.shape[0], pixels_gen.shape[0]
    if n_real == 0 or n_gen == 0:
        raise ValueError(f"Ensemble vide : {n_real} (réel) vs {n_gen} (généré)")
    a, b = np.ones(n_real) / n_real, np.ones(n_gen) / n_gen
    M = ot.dist(pixels_real, pixels_gen, metric='euclidean')
    return ot.emd2(a, b, M)

# =============================================
# 4. Calcul de la distance de Wasserstein sur l'ensemble des données
# =============================================
def compute_wasserstein_full(split_name, pair_size, model_dir, mnist_dataset, mnist_val_dataset):
    results = []
    # Charge les indices du split (sous-ensemble set_a pour le train)
    set_a = load_split_indices(split_name, pair_size)
    real_subset = Subset(mnist_dataset, set_a.tolist())
    if CONFIG["debug"]:
        print(f"   🔹 Images réelles (train) : {len(real_subset)}")

    # --- TRAIN ---
    gen_train_dir = os.path.join(CONFIG["generated_root"], model_dir, "train")
    if os.path.exists(gen_train_dir):
        gen_train_dataset = GeneratedImageDataset(gen_train_dir)
        if len(gen_train_dataset) > 0:
            # Charge TOUTES les images réelles et générées
            real_loader = DataLoader(real_subset, batch_size=CONFIG["batch_size"], shuffle=False)
            gen_loader = DataLoader(gen_train_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
            pixels_real = compute_all_pixels(real_loader)
            pixels_gen = compute_all_pixels(gen_loader)
            wasserstein_train = calculate_wasserstein(pixels_real, pixels_gen)
            if CONFIG["debug"]:
                print(f"   ✅ Wasserstein (train) : {wasserstein_train:.4f}")
            results.append({
                "model": model_dir,
                "split": split_name,
                "size": pair_size,
                "wasserstein_train": wasserstein_train,
            })
        else:
            print(f"   ⚠️ Aucun fichier PNG dans {gen_train_dir}")
    else:
        print(f"   ⚠️ Dossier train manquant : {gen_train_dir}")

    # --- VALIDATION ---
    gen_val_dir = os.path.join(CONFIG["generated_root"], model_dir, "val")
    if os.path.exists(gen_val_dir):
        gen_val_dataset = GeneratedImageDataset(gen_val_dir)
        if len(gen_val_dataset) > 0:
            real_loader = DataLoader(mnist_val_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
            gen_loader = DataLoader(gen_val_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
            pixels_real = compute_all_pixels(real_loader)
            pixels_gen = compute_all_pixels(gen_loader)
            wasserstein_val = calculate_wasserstein(pixels_real, pixels_gen)
            if CONFIG["debug"]:
                print(f"   ✅ Wasserstein (val) : {wasserstein_val:.4f}")
            results.append({
                "model": model_dir,
                "split": split_name,
                "size": pair_size,
                "wasserstein_val": wasserstein_val,
            })
        else:
            print(f"   ⚠️ Aucun fichier PNG dans {gen_val_dir}")
    else:
        print(f"   ⚠️ Dossier val manquant : {gen_val_dir}")
    return results

# =============================================
# 5. Fonction principale (inchangée sauf pour l'appel à compute_wasserstein_full)
# =============================================
def main():
    np.random.seed(CONFIG["random_seed"])
    device = torch.device(CONFIG["device"])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    mnist_dataset = datasets.MNIST(root=CONFIG["mnist_root"], train=True, download=True, transform=transform)
    mnist_val_dataset = datasets.MNIST(root=CONFIG["mnist_root"], train=False, download=True, transform=transform)
    model_dirs = [
        d for d in os.listdir(CONFIG["generated_root"])
        if os.path.isdir(os.path.join(CONFIG["generated_root"], d))
    ]
    if CONFIG["debug"]:
        print(f"🔹 Modèles détectés : {model_dirs}")

    all_results = []
    for model_dir in model_dirs:
        parts = model_dir.split('_')
        if len(parts) >= 5:
            split_name, pair_size = f"{parts[1]}_{parts[2]}", int(parts[3])
            if CONFIG["debug"]:
                print(f"\n🔹 Traitement de {model_dir} (split: {split_name}, taille: {pair_size})")
            results = compute_wasserstein_full(split_name, pair_size, model_dir, mnist_dataset, mnist_val_dataset)
            all_results.extend(results)
        else:
            print(f"⚠️ Format invalide pour {model_dir}")

    if all_results:
        df = pd.DataFrame(all_results)
        if CONFIG["debug"]:
            print(f"\n🔹 Résumé des résultats ({len(df)} lignes):")
            print(df.head())
        df.to_csv(CONFIG["output_csv"], index=False)
        print(f"✅ Résultats sauvegardés dans {CONFIG['output_csv']}")
    else:
        print("❌ Aucun résultat valide.")

if __name__ == "__main__":
    main()
