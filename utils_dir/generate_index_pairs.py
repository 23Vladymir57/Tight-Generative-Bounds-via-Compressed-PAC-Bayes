import os
import torch
import numpy as np

def generate_distinct_index_pairs(total_indices, pair_size, proportion=0.5, random_seed=42):
    """Génère UN SEUL couple d'indices distincts (set_a, set_b) de taille pair_size."""
    rng = np.random.RandomState(random_seed)
    all_indices = np.arange(total_indices)
    rng.shuffle(all_indices)
    selected = all_indices[:pair_size]
    split_at = int(pair_size * proportion)
    set_a = torch.tensor(selected[:split_at], dtype=torch.long)
    set_b = torch.tensor(selected[split_at:], dtype=torch.long)
    return [(set_a, set_b)]  # Retourne une liste avec un seul couple

def save_index_pairs(pairs, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    torch.save(pairs, filepath)
    print(f"✅ Sauvegardé: {filepath} (Set A: {len(pairs[0][0])}, Set B: {len(pairs[0][1])})")

if __name__ == "__main__":
    total_indices = 60000  # MNIST train
    splits = [
        {"name": "50_50", "proportion": 0.5},
        {"name": "80_20", "proportion": 0.8},
        {"name": "100_0", "proportion": 1.0},
    ]
    pair_sizes = [2000, 5000, 10000, 30000, 60000]

    for split in splits:
        split_name = split["name"]
        proportion = split["proportion"]
        print(f"\n--- Génération des splits {split_name} ---")
        for pair_size in pair_sizes:
            pairs = generate_distinct_index_pairs(total_indices, pair_size, proportion)
            output_dir = f"/home/miv09159/u/unet_fm/data/splits/{split_name}"
            filename = f"train_val_{pair_size}.pt"
            save_index_pairs(pairs, output_dir, filename)
