import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset
import os
import numpy as np

def split_and_save_mnist(data_dir="data", delta=0.5, transform=None):
    """Partitionne MNIST en pre_train (δ) et train (1-δ), puis sauvegarde."""
    if transform is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    # Chargement des données
    full_train_data = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    n_samples = len(full_train_data)
    indices = torch.randperm(n_samples)
    split = int(n_samples * delta)

    # Partitionnement
    pre_train_indices = indices[:split]
    train_indices = indices[split:]

    # Sauvegarde des indices
    os.makedirs(os.path.join(data_dir, "splits"), exist_ok=True)
    torch.save(pre_train_indices, os.path.join(data_dir, "splits", "pre_train_indices.pt"))
    torch.save(train_indices, os.path.join(data_dir, "splits", "train_indices.pt"))

    print(f"MNIST partitionné: {split} échantillons en pre_train, {n_samples-split} en train.")

if __name__ == "__main__":
    split_and_save_mnist(delta=0.5)
