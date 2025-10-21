#!/usr/bin/env python3
import os
import torch
import pandas as pd
from tqdm import tqdm

# =============================================
# 1. Configuration
# =============================================
CONFIG = {
    "pre_train_root": "/home/miv09159/u/unet_fm/results",
    "post_train_root": "/home/miv09159/u/unet_fm/results_post_train",
    "output_csv": "/home/miv09159/u/unet_fm/results_comparison/euclidean_distances.csv",
}

# =============================================
# 2. Fonction pour charger un modèle
# =============================================
def load_model(model_path):
    """Charge un modèle depuis un fichier .pt."""
    return torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)

# =============================================
# 3. Fonction pour calculer la distance euclidienne
# =============================================
def euclidean_distance(model1, model2):
    """Calcule la distance euclidienne entre les paramètres de deux modèles."""
    if model2 is None:
        return None
    distance = 0.0
    for (name, param1), (_, param2) in zip(model1.items(), model2.items()):
        distance += torch.sum((param1 - param2) ** 2).item()
    return distance ** 0.5

# =============================================
# 4. Fonction pour extraire les informations de split et size
# =============================================
def parse_split_dir(dirname):
    """Extrait split et size depuis un nom de dossier (ex: split_50_50_10000)."""
    parts = dirname.split('_')
    split = f"{parts[1]}_{parts[2]}"
    size = int(parts[3])
    return split, size

# =============================================
# 5. Calcul des distances
# =============================================
def compute_euclidean_distances():
    results = []
    pre_train_dirs = [
        d for d in os.listdir(CONFIG["pre_train_root"])
        if os.path.isdir(os.path.join(CONFIG["pre_train_root"], d))
    ]

    for pre_dir in tqdm(pre_train_dirs, desc="Calcul des distances euclidiennes"):
        split, size = parse_split_dir(pre_dir)
        pre_model_path = os.path.join(CONFIG["pre_train_root"], pre_dir, "final_model.pt")
        pre_model = load_model(pre_model_path)

        # Cas spécial pour les splits 100_0 (pas de post-entraînement)
        if split == "100_0":
            results.append({
                "split": split,
                "size": size,
                "k": None,
                "euclidean_distance": None,
            })
            continue

        # Chercher les dossiers post-entraînement correspondants
        post_dir = os.path.join(CONFIG["post_train_root"], pre_dir)
        if not os.path.exists(post_dir):
            print(f"⚠️ Dossier post-entraînement introuvable pour {pre_dir}")
            continue

        k_dirs = [
            d for d in os.listdir(post_dir)
            if os.path.isdir(os.path.join(post_dir, d)) and d.startswith("k_")
        ]

        for k_dir in k_dirs:
            k = k_dir.replace("k_", "")
            post_model_path = os.path.join(post_dir, k_dir, "final_model.pt")
            if not os.path.exists(post_model_path):
                print(f"⚠️ Modèle post-entraîné introuvable pour {pre_dir}/{k_dir}")
                continue

            post_model = load_model(post_model_path)
            distance = euclidean_distance(pre_model, post_model)
            results.append({
                "split": split,
                "size": size,
                "k": int(k),
                "euclidean_distance": distance,
            })

    return results

# =============================================
# 6. Main
# =============================================
def main():
    results = compute_euclidean_distances()
    df = pd.DataFrame(results)
    df.to_csv(CONFIG["output_csv"], index=False)
    print(f"✅ Résultats sauvegardés dans {CONFIG['output_csv']}")

if __name__ == "__main__":
    main()
