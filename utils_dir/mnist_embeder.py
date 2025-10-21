#!/usr/bin/env python3
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =============================================
# 1. Configuration
# =============================================
CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_root": "./data",  # Dossier pour MNIST
    "checkpoint_path": "/home/miv09159/u/unet_fm/checkpoints/mnist_embedding_net.pth",  # Chemin de sauvegarde
    "normalize": True,  # Normalisation à [-1, 1]
    "n_epochs": 100,
    "batch_size": 128,  # Augmenté pour accélérer l'entraînement
    "learning_rate": 1e-3,
    "random_seed": 42,
}

# =============================================
# 2. Modèle d'extraction (amélioré)
# =============================================
class MNISTEmbeddingNet(nn.Module):
    def __init__(self):
        super(MNISTEmbeddingNet, self).__init__()
        # Architecture plus profonde pour de meilleures features
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # 28x28 -> 28x28
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)  # 28x28 -> 28x28
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)  # 28x28 -> 28x28
        self.pool = nn.MaxPool2d(2, 2)  # Réduction par 2 à chaque pooling
        self.fc1 = nn.Linear(128 * 7 * 7, 256)  # Après 2 poolings: 28/4 = 7
        self.fc2 = nn.Linear(256, 128)  # Features finales de taille 128

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)  # 28x28 -> 14x14
        x = F.relu(self.conv2(x))
        x = self.pool(x)  # 14x14 -> 7x7
        x = F.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # Pas de ReLU ici pour préserver la dynamique des features
        return x

class MNISTClassifier(nn.Module):
    def __init__(self):
        super(MNISTClassifier, self).__init__()
        self.encoder = MNISTEmbeddingNet()
        self.classifier = nn.Linear(128, 10)  # 10 classes pour MNIST

    def forward(self, x):
        return self.classifier(self.encoder(x))

# =============================================
# 3. Fonctions utilitaires
# =============================================
def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) if CONFIG["normalize"] else transforms.Lambda(lambda x: x)
    ])

def train():
    # Initialisation
    torch.manual_seed(CONFIG["random_seed"])
    device = torch.device(CONFIG["device"])

    # Chargement des données
    transform = get_transform()
    train_data = datasets.MNIST(root=CONFIG["data_root"], train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root=CONFIG["data_root"], train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2)
    test_loader = DataLoader(test_data, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2)

    # Modèle et optimiseur
    model = MNISTClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=1e-5)  # Régularisation L2
    criterion = nn.CrossEntropyLoss()

    # Entraînement
    model.train()
    for epoch in range(CONFIG["n_epochs"]):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Affichage des progrès
        if (epoch + 1) % 10 == 0:
            train_loss = running_loss / len(train_loader)
            test_accuracy = evaluate(model, test_loader, device)
            print(f"Époque {epoch+1}/{CONFIG['n_epochs']} | Loss: {train_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%")

    # Sauvegarde de l'encodeur
    os.makedirs(os.path.dirname(CONFIG["checkpoint_path"]), exist_ok=True)
    torch.save(model.encoder.state_dict(), CONFIG["checkpoint_path"])
    print(f"✅ Modèle sauvegardé : {CONFIG['checkpoint_path']}")

    # Évaluation finale
    test_accuracy = evaluate(model, test_loader, device)
    print(f"Accuracy finale sur le test set : {test_accuracy:.2f}%")

def evaluate(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

# =============================================
# 4. Lancement
# =============================================
if __name__ == "__main__":
    print("Entraînement du modèle d'extraction sur MNIST complet...")
    train()
