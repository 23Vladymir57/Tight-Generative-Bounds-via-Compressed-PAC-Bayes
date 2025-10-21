#!/usr/bin/env python3
import os
import time
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchcfm.models.unet import UNetModel
from tqdm import tqdm
from utils_dir.pca_cpu import PCA

# ======================
# FONCTIONS UTILITAIRES POUR LA PCA
# ======================
def get_model_params(model):
    return torch.cat([p.data.clone().detach().flatten() for p in model.parameters()]).cpu().numpy()

# ======================
# CONFIGURATION DE BASE
# ======================
BASE_CONFIG = {
    "data_dir": "/home/miv09159/u/unet_fm/data",
    "batch_size": 128,
    "epochs": 10,
    "learning_rate": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "log_interval": 100,
    "checkpoint_interval": 10,
    "class_id": 5,
    "n_components": 20,  # Dimension réduite pour la PCA
}
device = torch.device(BASE_CONFIG["device"])

# ======================
# VÉRIFICATION DES DONNÉES MNIST
# ======================
def check_mnist_files(data_root):
    required_files = [
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte"
    ]
    raw_dir = os.path.join(data_root, "MNIST", "raw")
    for filename in required_files:
        filepath = os.path.join(raw_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing file: {filepath}. Decompress .gz files!")
    os.makedirs(os.path.join(data_root, "MNIST", "processed"), exist_ok=True)
    print("All MNIST files are present.")

# ======================
# CHARGEMENT DES DONNÉES MNIST
# ======================
def load_mnist_data(data_root):
    return datasets.MNIST(
        root=data_root,
        train=True,
        download=False,
        transform=transforms.Compose([transforms.ToTensor()]),
    )

# ======================
# BOUCLE D'ENTRAÎNEMENT
# ======================
def train_model(model, train_loader, optimizer, FM, epochs, output_dir, pca):
    model.train()
    for epoch in range(epochs):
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
            optimizer.step()
            epoch_loss += loss.item()
            if i % BASE_CONFIG["log_interval"] == 0:
                print(f"Epoch [{epoch}/{epochs}], Iter [{i}], Loss: {loss:.4f}, Time: {time.time() - start_time:.2f}s")
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch} completed. Average Loss: {avg_loss:.4f}")
    # Sauvegarde du modèle final
    torch.save(model.state_dict(), os.path.join(output_dir, "final_model.pt"))
    print(f"Final model parameters saved to {output_dir}/final_model.pt")
    # Mise à jour et sauvegarde de la PCA à la fin de l'entraînement
    params = get_model_params(model)
    pca.update(params)
    S, V = pca.get_svd()
    np.save(os.path.join(output_dir, "final_singular_values.npy"), S)
    np.save(os.path.join(output_dir, "final_singular_vectors.npy"), V)
    print(f"PCA results saved to {output_dir}/")

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    check_mnist_files(BASE_CONFIG["data_dir"])
    trainset = load_mnist_data(BASE_CONFIG["data_dir"])
    print(f"Total MNIST train size: {len(trainset)}")
    split_configs = [
        {"name": "50_50", "sizes": [2000, 5000, 10000, 30000, 60000], "proportion": 0.5},
        {"name": "80_20", "sizes": [2000, 5000, 10000, 30000, 60000], "proportion": 0.8},
        {"name": "100_0", "sizes": [2000, 5000, 10000, 30000, 60000], "proportion": 1.0},
    ]
    for config in split_configs:
        for pair_size in config["sizes"]:
            split_name = config["name"]
            output_dir = os.path.join("/home/miv09159/u/unet_fm/results", f"split_{split_name}_{pair_size}")
            os.makedirs(output_dir, exist_ok=True)
            print(f"\n=== Training on split {split_name} (size {pair_size}) ===")
            indices_path = os.path.join("/home/miv09159/u/unet_fm/data/splits", split_name, f"train_val_{pair_size}.pt")
            if not os.path.exists(indices_path):
                print(f"❌ File missing: {indices_path}. Skipping.")
                continue
            try:
                indices = torch.load(indices_path, weights_only=False)
                train_indices = indices[0][0]
                if len(train_indices) == 0:
                    raise ValueError("❌ Set A is empty!")
                if max(train_indices) >= len(trainset) or min(train_indices) < 0:
                    raise ValueError(f"❌ Invalid indices (out of range 0-{len(trainset)-1})!")
            except Exception as e:
                print(f"❌ Error loading indices: {e}")
                continue
            subset = Subset(trainset, train_indices)
            print(f"✅ Subset size: {len(subset)}")
            train_loader = torch.utils.data.DataLoader(
                subset, batch_size=BASE_CONFIG["batch_size"], shuffle=True, drop_last=True
            )
            try:
                first_batch = next(iter(train_loader))
                print(f"✅ First batch shape: {first_batch[0].shape}")
            except StopIteration:
                print(f"❌ DataLoader is empty for {split_name}/{pair_size}. Skipping.")
                continue
            model = UNetModel(
                dim=(1, 28, 28),
                num_channels=32,
                num_res_blocks=1,
                num_classes=10,
                class_cond=True
            ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=BASE_CONFIG["learning_rate"])
            FM = ConditionalFlowMatcher(sigma=0.0)
            pca = PCA(model, sub_dim=BASE_CONFIG["n_components"])
            train_model(
                model, train_loader, optimizer, FM,
                BASE_CONFIG["epochs"]*(30000//pair_size),
                output_dir,
                pca
            )
    print("\nAll splits processed.")
