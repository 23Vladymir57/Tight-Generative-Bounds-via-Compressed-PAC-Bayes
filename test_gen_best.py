#!/usr/bin/env python3
import os
import re

def find_max_epoch_model(dir_path):
    """Trouve le fichier model_epoch_k.pt avec le plus grand k dans le répertoire."""
    max_epoch = -1
    best_model_path = None
    for f in os.listdir(dir_path):
        match = re.match(r"model_epoch_(\d+)\.pt", f)
        if match:
            epoch = int(match.group(1))
            if epoch > max_epoch:
                max_epoch = epoch
                best_model_path = os.path.join(dir_path, f)
    return best_model_path, max_epoch

def test_epoch_selection(model_dirs):
    """Teste que le modèle sélectionné est bien celui avec l'époque maximale."""
    for model_name, dir_path in model_dirs:
        print(f"\n--- Test pour {model_name} (répertoire: {dir_path}) ---")
        # Liste tous les fichiers model_epoch_*.pt
        epoch_files = [f for f in os.listdir(dir_path) if re.match(r"model_epoch_\d+\.pt", f)]
        if not epoch_files:
            print("  ❌ Aucun fichier model_epoch_*.pt trouvé.")
            continue
        epoch_files.sort()
        print(f"  Fichiers trouvés : {epoch_files}")

        # Trouve le modèle avec l'époque maximale
        best_model_path, max_epoch = find_max_epoch_model(dir_path)
        if best_model_path:
            print(f"  ➡ Modèle sélectionné : {os.path.basename(best_model_path)} (époque {max_epoch})")

            # Vérification manuelle
            expected_max_epoch = max(int(re.search(r"model_epoch_(\d+)\.pt", f).group(1)) for f in epoch_files)
            expected_model = f"model_epoch_{expected_max_epoch}.pt"
            if os.path.basename(best_model_path) == expected_model:
                print(f"  ✅ OK : correspond bien à l'époque maximale ({expected_max_epoch})")
            else:
                print(f"  ❌ ERREUR : devrait être {expected_model}")
        else:
            print("  ❌ Aucun modèle sélectionné.")

# ======================
# LISTE DES RÉPERTOIRES À TESTER
# ======================
initial_model_dirs = [
    ("split_50_50_2000", "/home/miv09159/u/unet_fm/results/split_50_50_2000"),
    ("split_50_50_5000", "/home/miv09159/u/unet_fm/results/split_50_50_5000"),
    ("split_50_50_10000", "/home/miv09159/u/unet_fm/results/split_50_50_10000"),
    ("split_50_50_30000", "/home/miv09159/u/unet_fm/results/split_50_50_30000"),
    ("split_80_20_2000", "/home/miv09159/u/unet_fm/results/split_80_20_2000"),
    ("split_80_20_5000", "/home/miv09159/u/unet_fm/results/split_80_20_5000"),
    ("split_80_20_10000", "/home/miv09159/u/unet_fm/results/split_80_20_10000"),
    ("split_80_20_30000", "/home/miv09159/u/unet_fm/results/split_80_20_30000"),
]

ks = [2, 5, 10, 20]
post_train_model_dirs = []
for k in ks:
    for split in ["split_50_50_2000", "split_50_50_5000", "split_50_50_10000", "split_50_50_30000",
                  "split_80_20_2000", "split_80_20_5000", "split_80_20_10000", "split_80_20_30000"]:
        dir_path = f"/home/miv09159/u/unet_fm/results_post_train/{split}/k_{k}"
        if os.path.exists(dir_path):
            post_train_model_dirs.append((f"{split}_k{k}", dir_path))

# ======================
# LANCEMENT DES TESTS
# ======================
print("=== TEST DES MODÈLES INITIAUX ===")
test_epoch_selection(initial_model_dirs)

print("\n=== TEST DES MODÈLES POST-ENTRAÎNEMENT ===")
test_epoch_selection(post_train_model_dirs)
