#!/usr/bin/env python3
import os
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset, ConcatDataset
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchcfm.models.unet import UNetModel
from tqdm import tqdm

# ======================
# FONCTIONS UTILITAIRES
# ======================
def get_model_params(model):
    return torch.cat([p.data.clone().detach().flatten() for p in model.parameters()]).cpu().numpy()

def set_model_params(model, params):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(torch.from_numpy(params[offset:offset + numel]).view_as(p).to(p.device))
        offset += numel

def project(x, W, S_k):
    y = W.T @ x
    return W @ y

# ======================
# CONFIGURATION GLOBALE
# ======================
BASE_CONFIG = {
    "data_dir": "/home/miv09159/u/unet_fm/data",
    "pca_S_dir": "/home/miv09159/u/unet_fm/results/{split_dir}/final_singular_values.npy", 
    "pca_V_dir": "/home/miv09159/u/unet_fm/results/{split_dir}/final_singular_vectors.npy",
    "batch_size": 128,
    "epochs": 10,
    "learning_rate": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "sigma": 1.0,
    "ks": [2, 5, 10, 20],
}
device = torch.device(BASE_CONFIG["device"])

# ======================
# VÉRIFICATION DES DONNÉES MNIST
# ======================
def check_mnist_files(data_root):
    required_files = [
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte"
    ]
    raw_dir = os.path.join(data_root, "MNIST", "raw")
    for filename in required_files:
        filepath = os.path.join(raw_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing file: {filepath}. Decompress .gz files!")
    os.makedirs(os.path.join(data_root, "MNIST", "processed"), exist_ok=True)
    print("All MNIST files are present.")

# ======================
# BOUCLE DE POST-ENTRAÎNEMENT
# ======================
def post_train_model(model, train_loader, optimizer, FM, W, S_k, epochs, output_dir):
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for i, (x1, y) in enumerate(tqdm(train_loader)):
            x1, y = x1.to(device), y.to(device)
            x0 = torch.randn_like(x1) * 0.1 + 0.5
            t, xt, ut = FM.sample_location_and_conditional_flow(x0, x1)
            vt = model(t, xt, y)
            loss = torch.mean((vt - ut) ** 2)
            optimizer.zero_grad()
            loss.backward()
            # Projection du gradient
            grad_vec = torch.cat([p.grad.data.clone().flatten() for p in model.parameters()]).cpu().numpy()
            grad_proj = project(grad_vec, W, S_k)
            offset = 0
            for p in model.parameters():
                numel = p.numel()
                p.grad.data.copy_(torch.from_numpy(grad_proj[offset:offset + numel]).view_as(p.grad).to(p.device))
                offset += numel
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch} completed. Average Loss: {avg_loss:.4f}")
    # Sauvegarde du modèle final
    torch.save(model.state_dict(), os.path.join(output_dir, "final_model.pt"))
    print(f"Final model parameters saved to {output_dir}/final_model.pt")

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    check_mnist_files(BASE_CONFIG["data_dir"])
    split_configs = [
        {"name": "50_50", "sizes": [2000, 5000, 10000, 30000, 60000]},
        {"name": "80_20", "sizes": [2000, 5000, 10000, 30000, 60000]},
        {"name": "100_0", "sizes": [2000, 5000, 10000, 30000, 60000]},
    ]

    for config in split_configs:
        for pair_size in config["sizes"]:
            split_dir = f"split_{config['name']}_{pair_size}"
            print(f"\n=== Post-training for {split_dir} ===")

            pca_S_path = BASE_CONFIG["pca_S_dir"].format(split_dir=split_dir)
            pca_V_path = BASE_CONFIG["pca_V_dir"].format(split_dir=split_dir)
            if not os.path.exists(pca_S_path) or not os.path.exists(pca_V_path):
                print(f"❌ PCA files missing for {split_dir}. Skipping.")
                continue

            S = np.load(pca_S_path)
            U = np.load(pca_V_path)

            for k in BASE_CONFIG["ks"]:
                print(f"\n--- Post-training for k={k} ---")
                W = U[:, -k:]
                S_k = S[-k:]
                output_dir = f"/home/miv09159/u/unet_fm/results_post_train/{split_dir}/k_{k}"
                os.makedirs(output_dir, exist_ok=True)

                if config["name"] == "100_0":
                    print(f"Split {split_dir}: no post-training (100_0).")
                    continue

                indices_path = f"/home/miv09159/u/unet_fm/data/splits/{config['name']}/train_val_{pair_size}.pt"
                if not os.path.exists(indices_path):
                    print(f"❌ Indices file missing: {indices_path}. Skipping.")
                    continue

                indices = torch.load(indices_path, weights_only=False)
                set_a, set_b = indices[0]

                trainset = datasets.MNIST(
                    root=BASE_CONFIG["data_dir"],
                    train=True,
                    download=False,
                    transform=transforms.Compose([transforms.ToTensor()]),
                )
                combined_subset = ConcatDataset([Subset(trainset, set_a), Subset(trainset, set_b)])
                train_loader = torch.utils.data.DataLoader(
                    combined_subset, batch_size=BASE_CONFIG["batch_size"], shuffle=True, drop_last=True
                )
                print(f"Data loaded. Total samples: {len(combined_subset)}")

                pretrained_path = f"/home/miv09159/u/unet_fm/results/{split_dir}/final_model.pt"
                if not os.path.exists(pretrained_path):
                    print(f"❌ Pretrained model missing: {pretrained_path}. Skipping.")
                    continue

                model = UNetModel(
                    dim=(1, 28, 28),
                    num_channels=32,
                    num_res_blocks=1,
                    num_classes=10,
                    class_cond=True
                ).to(device)
                pretrained_state_dict = torch.load(pretrained_path, weights_only=True)
                model.load_state_dict(pretrained_state_dict)

                # Ajout du bruit projeté
                params = get_model_params(model)
                noise = BASE_CONFIG["sigma"] * np.random.randn(*params.shape)
                noise_proj = project(noise, W, S_k)
                params_noisy = params + noise_proj
                set_model_params(model, params_noisy)

                optimizer = torch.optim.Adam(model.parameters(), lr=BASE_CONFIG["learning_rate"])
                FM = ConditionalFlowMatcher(sigma=0.0)

                post_train_model(
                    model, train_loader, optimizer, FM,
                    W, S_k,
                    BASE_CONFIG["epochs"]*(30000//pair_size),
                    output_dir
                )

    print("\nAll post-training sessions completed.")
