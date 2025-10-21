import torch
import numpy as np
from torch.utils.data import Dataset, Subset

class MNISTDataset(Dataset):
    """Dataset personnalisé pour les données MNIST chargées depuis des fichiers .pt."""
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]

def load_and_combine_mnist(train_path, test_path, random_seed=42):
    """
    Charge et combine les données d'entraînement et de test MNIST en un seul ensemble mélangé.

    Args:
        train_path (str): Chemin vers training.pt.
        test_path (str): Chemin vers test.pt.
        random_seed (int): Graine pour la reproductibilité du mélange.

    Returns:
        tuple: (combined_dataset, all_indices)
    """
    # Charger les données
    train_data = torch.load(train_path)
    test_data = torch.load(test_path)

    # Combiner les données
    all_images = torch.cat([train_data[0], test_data[0]], dim=0)
    all_targets = torch.cat([train_data[1], test_data[1]], dim=0)
    all_indices = np.arange(len(all_images))

    # Mélanger les indices
    rng = np.random.RandomState(random_seed)
    rng.shuffle(all_indices)
    all_images = all_images[all_indices]
    all_targets = all_targets[all_indices]

    # Créer un dataset combiné
    combined_dataset = MNISTDataset(all_images, all_targets)

    return combined_dataset, all_indices

def select_subset_by_indices(dataset, indices):
    """
    Sélectionne un sous-ensemble de données à partir d'une liste d'indices.

    Args:
        dataset: Dataset PyTorch.
        indices (list): Liste d'indices à sélectionner.

    Returns:
        Subset: Sous-ensemble des données.
    """
    return Subset(dataset, indices)

# Exemple d'utilisation (optionnel)
if __name__ == "__main__":
    train_path = "/home/miv09159/u/unet_fm/data/MNIST/processed/training.pt"
    test_path = "/home/miv09159/u/unet_fm/data/MNIST/processed/test.pt"
    combined_dataset, all_indices = load_and_combine_mnist(train_path, test_path)
    print(f"Combined dataset size: {len(combined_dataset)}")

    # Exemple : tirer une partition de 1000 échantillons aléatoires
    selected_indices = np.random.choice(all_indices, size=1000, replace=False)
    subset = select_subset_by_indices(combined_dataset, selected_indices)
    print(f"Subset size: {len(subset)}")
