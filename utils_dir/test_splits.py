import torch
indices = torch.load("/home/volodimir/Documents/Generalisation_modèles_gen/gen_models/unet_fm/data/splits/50_50/train_val_2000.pt", weights_only=True)
print(f"Set A: {len(indices[0][0])} indices")  # Doit afficher 1000 pour 50/50
print(f"Set B: {len(indices[0][1])} indices")  # Doit afficher 1000 pour 50/50
