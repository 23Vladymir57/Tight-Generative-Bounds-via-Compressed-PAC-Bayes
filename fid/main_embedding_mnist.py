import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.optim as optim
import os

from utils_mnist_fid import MNISTEmbeddingNet


dataset = 'fmnist'
# normalize = True
normalize = False
n_epochs = 500
print(f'Dataset {dataset}')
print(f'n epochs {n_epochs}')

if normalize:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
else:
    transform = transforms.Compose([transforms.ToTensor()])
# -----------------------------
# Step 1: Define Embedding Net
# -----------------------------
# Done in utils_mnist_fid.py


# -------------------------------
# Step 2: Classifier (for training)
# -------------------------------
class MNISTClassifier(nn.Module):
    def __init__(self):
        super(MNISTClassifier, self).__init__()
        self.encoder = MNISTEmbeddingNet()
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = self.encoder(x)
        return self.classifier(x)


# ------------------------
# Step 3: Training Routine
# ------------------------
def train_classifier():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTClassifier().to(device)

    if dataset == 'mnist':
        train_data = datasets.MNIST(
            './data', train=True, download=True, transform=transform)
    elif dataset == 'fmnist':
        train_data = datasets.FashionMNIST(
            './data', train=True, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(n_epochs + 1):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

        if (epoch > 0) and (epoch % 100 == 0):
            # Save only the encoder weights
            os.makedirs("checkpoints", exist_ok=True)
            path_embedder = f"{dataset}_{normalize}_{epoch}_embedder.pth"
            torch.save(model.encoder.state_dict(), path_embedder)
            print(f"Embedding network saved to {path_embedder}")
    return model, path_embedder

# ------------------------
# Step 4: Load Embedding Only
# ------------------------
def load_embedding_model(path_model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedder = MNISTEmbeddingNet().to(device)
    embedder.load_state_dict(torch.load(path_model, map_location=device))
    embedder.eval()
    return embedder

# ------------------------
# Usage
# ------------------------
if __name__ == "__main__":
    model, _ = train_classifier()
    model.eval()

    if dataset == 'mnist':
        test_data = datasets.MNIST(
            './data', train=False, download=True, transform=transform)
    elif dataset == 'fmnist':
        test_data = datasets.FashionMNIST(
            './data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_data, batch_size=128, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)  # classifier output
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")






  