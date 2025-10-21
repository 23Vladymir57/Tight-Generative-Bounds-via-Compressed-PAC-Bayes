import torch
import matplotlib.pyplot as plt
import random
import os

def test_class_mnist(class_id, base_dir="mnist_by_class"):
    if class_id not in range(10):
        print("Classe invalide. Choisis un nombre entre 0 et 9.")
        return

    # Chemins des fichiers
    pretrain_path = os.path.join(base_dir, f"class_{class_id}", "pretrain.pt")
    train_path = os.path.join(base_dir, f"class_{class_id}", "train.pt")
    val_path = os.path.join(base_dir, f"class_{class_id}", "val.pt")

    # Chargement des ensembles
    pretrain = torch.load(pretrain_path)
    train = torch.load(train_path)
    val = torch.load(val_path)

    # Tailles des ensembles
    print(f"\n--- Classe {class_id} ---")
    print(f"Préentraînement : {len(pretrain['images'])} images")
    print(f"Entraînement : {len(train['images'])} images")
    print(f"Validation : {len(val['images'])} images")

    # Sélection aléatoire d'une image par ensemble
    pretrain_idx = random.randint(0, len(pretrain['images']) - 1)
    train_idx = random.randint(0, len(train['images']) - 1)
    val_idx = random.randint(0, len(val['images']) - 1)

    # Affichage groupé
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(pretrain['images'][pretrain_idx].squeeze(), cmap='gray')
    axes[0].set_title(f"Préentraînement\nLabel: {pretrain['labels'][pretrain_idx].item()}")
    axes[0].axis('off')

    axes[1].imshow(train['images'][train_idx].squeeze(), cmap='gray')
    axes[1].set_title(f"Entraînement\nLabel: {train['labels'][train_idx].item()}")
    axes[1].axis('off')

    axes[2].imshow(val['images'][val_idx].squeeze(), cmap='gray')
    axes[2].set_title(f"Validation\nLabel: {val['labels'][val_idx].item()}")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    class_id = int(input("Choisis une classe (0-9) : "))
    test_class_mnist(class_id)
