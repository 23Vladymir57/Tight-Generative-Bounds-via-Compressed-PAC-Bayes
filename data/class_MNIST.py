import torch
import os
from torch.utils.data import random_split

# Chemins vers tes fichiers
train_path = "/home/volodimir/Documents/Generalisation_modèles_gen/gen_models/flow_matching_mnist/data/MNIST/processed/training.pt"
test_path = "/home/volodimir/Documents/Generalisation_modèles_gen/gen_models/flow_matching_mnist/data/MNIST/processed/test.pt"
output_dir = "mnist_by_class"
os.makedirs(output_dir, exist_ok=True)

# Chargement des données (suppose que le fichier est un tuple (images, labels))
train_images, train_labels = torch.load(train_path)
test_images, test_labels = torch.load(test_path)

# Création des sous-ensembles par classe
for class_id in range(10):
    class_dir = os.path.join(output_dir, f"class_{class_id}")
    os.makedirs(class_dir, exist_ok=True)

    # Filtrer les indices pour la classe courante
    train_mask = (train_labels == class_id)
    test_mask = (test_labels == class_id)
    train_indices = torch.where(train_mask)[0]

    # Split train en pretrain (50%) et train (50%)
    pretrain_size = len(train_indices) // 2
    train_size = len(train_indices) - pretrain_size
    pretrain_indices, train_indices = random_split(train_indices, [pretrain_size, train_size])

    # Création des sous-ensembles
    pretrain_images = train_images[pretrain_indices]
    pretrain_labels = train_labels[pretrain_indices]
    train_images_subset = train_images[train_indices]
    train_labels_subset = train_labels[train_indices]
    val_images = test_images[test_mask]
    val_labels = test_labels[test_mask]

    # Sauvegarde
    torch.save(
        {"images": pretrain_images, "labels": pretrain_labels},
        os.path.join(class_dir, "pretrain.pt")
    )
    torch.save(
        {"images": train_images_subset, "labels": train_labels_subset},
        os.path.join(class_dir, "train.pt")
    )
    torch.save(
        {"images": val_images, "labels": val_labels},
        os.path.join(class_dir, "val.pt")
    )

print(f"Sous-ensembles sauvegardés dans {output_dir}")
