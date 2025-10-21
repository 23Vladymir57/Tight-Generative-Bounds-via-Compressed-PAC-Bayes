#!/usr/bin/env python3
import os
import torch
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image
from tqdm import tqdm

# Configuration (réutilisée de ton script)
CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "mnist_root": "./data",
    "embedder_path": "/home/miv09159/u/unet_fm/checkpoints/mnist_embedding_net.pth",
    "batch_size": 128,
    "random_seed": 42,
}

# Définition du Dataset et du modèle (réutilisés)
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

class MNISTEmbeddingNet(torch.nn.Module):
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

def compute_embeddings(dataloader, model, device):
    model.eval()
    features = []
    with torch.no_grad():
        for x, _ in tqdm(dataloader, desc="Calcul des embeddings"):
            x = x.to(device)
            feats = model(x).cpu().numpy()
            features.append(feats)
    return np.concatenate(features, axis=0)

def compute_diameter(features):
    # Calcule la matrice des distances euclidiennes entre tous les embeddings
    distances = cdist(features, features, 'euclidean')
    # Le diamètre est la distance maximale
    diameter = np.max(distances)
    return diameter

def main():
    device = torch.device(CONFIG["device"])
    # Charger MNIST
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    mnist_dataset = datasets.MNIST(root=CONFIG["mnist_root"], train=True, download=True, transform=transform)
    mnist_loader = DataLoader(mnist_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
    # Charger l'embedeur
    embedder = MNISTEmbeddingNet().to(device)
    embedder.load_state_dict(torch.load(CONFIG["embedder_path"], map_location=device, weights_only=True))
    # Calculer les embeddings
    features = compute_embeddings(mnist_loader, embedder, device)
    # Calculer le diamètre
    diameter = compute_diameter(features)
    print(f"Diamètre de l'image de MNIST par l'embedeur: {diameter:.4f}")

if __name__ == "__main__":
    main()
