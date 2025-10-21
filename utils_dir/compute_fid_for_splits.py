#!/usr/bin/env python3
import os
import torch
import numpy as np
import pandas as pd
from scipy import linalg
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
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
    "embedder_path": "/home/miv09159/u/unet_fm/checkpoints/mnist_embedding_net.pth",
    "output_csv": "/home/miv09159/u/unet_fm/results_comparison/fid_results_final.csv",
    "batch_size": 128,
    "random_seed": 42,
}

# =============================================
# 2. Définition des datasets
# =============================================
class GeneratedImageDataset(Dataset):
    """Dataset pour charger les images générées (train ou val)."""
    def __init__(self, root_dir, split="train"):
        self.root_dir = root_dir  # Chemin complet vers le dossier train/ ou val/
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

class MNISTEmbeddingNet(torch.nn.Module):
    """Réseau pour extraire les features des images MNIST."""
    def __init__(self):
        super(MNISTEmbeddingNet, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = torch.nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(128 * 7 * 7, 256)
        self.fc2 = torch.nn.Linear(256, 128)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# =============================================
# 3. Fonctions utilitaires
# =============================================
def compute_statistics(dataloader, model, device):
    model.eval()
    features = []
    with torch.no_grad():
        for x, _ in tqdm(dataloader, desc="Calcul des statistiques"):
            x = x.to(device)
            feats = model(x).cpu().numpy()
            features.append(feats)
    features = np.concatenate(features, axis=0)
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma

def calculate_fid(mu1, sigma1, mu2, sigma2, eps=1e-6):
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = np.sum((mu1 - mu2) ** 2) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

def load_split_indices(split_name, pair_size):
    """Charge les indices set_a pour un split donné."""
    filepath = os.path.join(CONFIG["splits_root"], split_name, f"train_val_{pair_size}.pt")
    pairs = torch.load(filepath, weights_only=True)
    set_a, _ = pairs[0]  # On ne garde que set_a
    return set_a

# =============================================
# 4. Calcul du FID
# =============================================
def compute_fid_for_config(split_name, pair_size, model_dir, mnist_dataset, mnist_val_dataset, device):
    """Calcule le FID pour une configuration donnée."""
    embedder = MNISTEmbeddingNet().to(device)
    embedder.load_state_dict(torch.load(CONFIG["embedder_path"], map_location=device, weights_only=True))

    results = []

    # Charger les indices du split
    set_a = load_split_indices(split_name, pair_size)

    # MNIST train subset
    real_subset = Subset(mnist_dataset, set_a.tolist())
    real_loader = DataLoader(real_subset, batch_size=CONFIG["batch_size"], shuffle=False)

    # Images générées pour le train
    gen_train_dir = os.path.join(CONFIG["generated_root"], model_dir, "train")
    if os.path.exists(gen_train_dir):
        gen_train_dataset = GeneratedImageDataset(gen_train_dir)
        if len(gen_train_dataset) > 0:
            gen_train_loader = DataLoader(gen_train_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
            mu_real, sigma_real = compute_statistics(real_loader, embedder, device)
            mu_gen, sigma_gen = compute_statistics(gen_train_loader, embedder, device)
            fid_train = calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen)
            results.append({
                "model": model_dir,
                "split": split_name,
                "size": pair_size,
                "fid_train": fid_train,
            })
            print(f"FID (train, {model_dir}): {fid_train:.4f}")
        else:
            print(f"⚠️ Aucun fichier PNG trouvé dans {gen_train_dir}")
    else:
        print(f"⚠️ Dossier introuvable: {gen_train_dir}")

    # Images générées pour la validation
    gen_val_dir = os.path.join(CONFIG["generated_root"], model_dir, "val")
    if os.path.exists(gen_val_dir):
        gen_val_dataset = GeneratedImageDataset(gen_val_dir)
        if len(gen_val_dataset) > 0:
            gen_val_loader = DataLoader(gen_val_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
            val_loader = DataLoader(mnist_val_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
            mu_real, sigma_real = compute_statistics(val_loader, embedder, device)
            mu_gen, sigma_gen = compute_statistics(gen_val_loader, embedder, device)
            fid_val = calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen)
            results.append({
                "model": model_dir,
                "split": split_name,
                "size": pair_size,
                "fid_val": fid_val,
            })
            print(f"FID (val, {model_dir}): {fid_val:.4f}")
        else:
            print(f"⚠️ Aucun fichier PNG trouvé dans {gen_val_dir}")
    else:
        print(f"⚠️ Dossier introuvable: {gen_val_dir}")

    return results

# =============================================
# 5. Main
# =============================================
def main():
    device = torch.device(CONFIG["device"])

    # Charger MNIST
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    mnist_dataset = datasets.MNIST(root=CONFIG["mnist_root"], train=True, download=True, transform=transform)
    mnist_val_dataset = datasets.MNIST(root=CONFIG["mnist_root"], train=False, download=True, transform=transform)

    # Liste des configurations à évaluer
    model_dirs = [
        d for d in os.listdir(CONFIG["generated_root"])
        if os.path.isdir(os.path.join(CONFIG["generated_root"], d))
    ]

    # Extraire les informations de split et de taille à partir des noms de dossiers
    all_results = []
    for model_dir in model_dirs:
        # Exemple: "split_80_20_10000_k_20" -> split_name="80_20", pair_size=10000
        parts = model_dir.split('_')
        if len(parts) >= 5:  # Exemple: split_80_20_10000_k_20
            split_name = f"{parts[1]}_{parts[2]}"  # 80_20
            pair_size = int(parts[3])  # 10000
            print(f"\n🔹 Calcul du FID pour {model_dir} (split: {split_name}, size: {pair_size})")
            results = compute_fid_for_config(split_name, pair_size, model_dir, mnist_dataset, mnist_val_dataset, device)
            all_results.extend(results)

    # Sauvegarder les résultats
    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(CONFIG["output_csv"], index=False)
        print(f"\n✅ Résultats sauvegardés dans {CONFIG['output_csv']}")
    else:
        print("\n❌ Aucun résultat à sauvegarder. Vérifiez les messages d'erreur ci-dessus.")

if __name__ == "__main__":
    main()
