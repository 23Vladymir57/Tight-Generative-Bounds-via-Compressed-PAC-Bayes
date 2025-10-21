import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from scipy.linalg import sqrtm

# --- Modèle "Inception" adapté pour MNIST (à remplacer par ton modèle pré-entraîné) ---
class MNISTFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 64)  # Couche pour extraire les features

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- Charger un modèle pré-entraîné (exemple : un classifieur MNIST) ---
def load_pretrained_mnist_model(path=None):
    model = MNISTFeatureExtractor()
    if path:
        model.load_state_dict(torch.load(path))
    return model

# --- Calcul des statistiques ---
def calculate_statistics(dataloader, model, device):
    model.eval()
    features = []
    with torch.no_grad():
        for batch, _ in dataloader:
            batch = batch.to(device)
            feat = model(batch)
            features.append(feat.cpu().numpy())
    features = np.concatenate(features, axis=0)
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma

# --- Calcul du FID ---
def calculate_fid(mu1, sigma1, mu2, sigma2):
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid

# --- Préparation des données MNIST ---
def get_mnist_dataloader(batch_size=64, train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.MNIST('./data', train=train, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

# --- Exemple d'utilisation ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Remplace par ton modèle pré-entraîné
    model = load_pretrained_mnist_model("path/vers/modele_pretraine.pt").to(device)

    # Charger les données réelles et générées
    real_loader = get_mnist_dataloader(train=True)
    fake_loader = get_mnist_dataloader(train=False)  # Remplace par tes images générées

    # Calculer les statistiques
    mu_real, sigma_real = calculate_statistics(real_loader, model, device)
    mu_fake, sigma_fake = calculate_statistics(fake_loader, model, device)

    # Calculer le FID
    fid = calculate_fid(mu_real, sigma_real, mu_fake, sigma_fake)
    print(f"FID: {fid:.2f}")
