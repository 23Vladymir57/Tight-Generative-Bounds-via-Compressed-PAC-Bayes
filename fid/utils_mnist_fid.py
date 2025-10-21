import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import linalg


from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder
from torchvision.io import read_image
from torchvision.datasets.folder import default_loader
from torchvision import transforms
from torch.utils.data import Dataset, Subset, DataLoader
import os
from PIL import Image


class GeneratedImageDataset(Dataset):
    def __init__(self, image_dir, transform):
        self.image_dir = image_dir
        self.image_paths = sorted([
            os.path.join(image_dir, f) for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.transform = transforms.Compose([
            transforms.Grayscale(),               # Ensure grayscale
            transforms.Resize((28, 28)),
            transform
            # transforms.ToTensor(),               # Converts to [0, 1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx])
        return self.transform(img), 0  # Dummy label


class MNISTEmbeddingNet(nn.Module):
    def __init__(self):
        super(MNISTEmbeddingNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(64 * 12 * 12, 128)

    def forward(self, x):
        x = F.relu(self.conv1(x))           # [B, 32, 26, 26]
        x = F.relu(self.conv2(x))           # [B, 64, 24, 24]
        x = F.max_pool2d(x, 2)              # [B, 64, 12, 12]
        x = torch.flatten(x, 1)             # [B, 64*12*12]
        x = self.fc1(x)                     # [B, 128]
        return x


def compute_statistics(dataloader, model, device):
    model.eval()
    features = []

    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            feats = model(x).cpu().numpy()
            # assert feats.shape[1] == 128  # check the embedding size
            features.append(feats)

    features = np.concatenate(features, axis=0)
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    assert mu.shape[0] == 128
    return mu, sigma


def calculate_fid(mu1, sigma1, mu2, sigma2, eps=1e-6):
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = np.sum((mu1 - mu2) ** 2) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid


def compute_fid_mnist(path_gen_images, train=True, dataset='mnist'):

    # TODO Cache MNIST mean and cov?
    # Load real MNIST
    print(f'Dataset: {dataset}')
    # normalize = False
    normalize = True
    n_epochs = 100  # number of epochs in the classifier where the embedding is taken from

    if normalize:
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    else:
        transform = transforms.Compose([transforms.ToTensor()])

    transform = transforms.Compose([transforms.ToTensor()])
    # transform = transforms.Compose(
    #     [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

    if dataset == 'mnist':
        get_dataset = datasets.MNIST
        # transform = transforms.Compose(
        #     [transforms.ToTensor()])  # TODO retrain classif with norm 0.5
    elif dataset == 'fmnist':
        get_dataset = datasets.FashionMNIST
        # transform = transforms.Compose([transforms.ToTensor()])
        # transform = transforms.Compose(
        #     [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    else:
        raise ValueError(f'Dataset {dataset} not handled')

    real_dataset = get_dataset(
        root="./data", train=train, download=True, transform=transform)
    real_loader = DataLoader(real_dataset, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTEmbeddingNet().to(device)
    # path_embedding = f"{dataset}_embedder.pth"
    path_embedder = f"{dataset}_{normalize}_{n_epochs}_embedder.pth"
    model.load_state_dict(torch.load(path_embedder, map_location=device))
    model.eval()
    # Load generated images
    # run_id = "aa647d7f47f749299d62d6ff81bf2054"
    # path_gen_images = os.path.join("/home/bq106336/mean_cfm/samples", run_id)
    gen_dataset = GeneratedImageDataset(path_gen_images, transform)
    gen_loader = DataLoader(gen_dataset, batch_size=128, shuffle=False)

    # Compute stats
    mu_gen, sigma_gen = compute_statistics(gen_loader, model, device)
    mu_real, sigma_real = compute_statistics(real_loader, model, device)

    # FID score
    fid = calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen)
    # print(f"FID: {fid:.4f}")
    return fid


if __name__ == "__main__":
    # path_gen_images = "/home/bq106336/mean_cfm/samples/86819aab22ac453a84a55cbce029e64b/solver_dopri5/inte_steps_50/ema_False/50k/step_40"
    # compute_fid_mnist(path_gen_images)

    # import ipdb; ipdb.set_trace()
    dataset = 'fmnist'
    if dataset == 'mnist':
        get_dataset = datasets.MNIST
        transform = transforms.Compose(
            [transforms.ToTensor()])  # TODO retrain classif with norm 0.5
    elif dataset == 'fmnist':
        get_dataset = datasets.FashionMNIST
        transform = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    else:
        raise ValueError(f'Dataset {dataset} not handled')
    # Split real MNIST into two disjoint sets:
    # e.g., first 10k samples vs. next 10k samples
    # Create two non-overlapping subsets from MNIST
    real_dataset = get_dataset(
        root="./data", train=True, download=True, transform=transform)
    subset1 = Subset(real_dataset, indices=list(range(0, 10000)))
    subset2 = Subset(real_dataset, indices=list(range(10000, 20000)))

    # Load them into DataLoaders
    loader1 = DataLoader(subset1, batch_size=128, shuffle=False)
    loader2 = DataLoader(subset2, batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTEmbeddingNet().to(device)
    # path_embedding = f"{dataset}_embedder.pth"
    n_epochs = 100
    normalize = True
    path_embedder = f"{dataset}_{normalize}_{n_epochs}_embedder.pth"
    model.load_state_dict(torch.load(path_embedder, map_location=device))
    model.eval()
    mu_real, sigma_real = compute_statistics(loader1, model, device)
    mu_gen, sigma_gen = compute_statistics(loader2, model, device)
    # FID score
    fid = calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen)
    print(f"FID train train: {fid:.4f}")

    # real_loader_1 = DataLoader(Subset(mnist_dataset, list(range(0, 10000))), batch_size=128)
    # real_loader_2 = DataLoader(Subset(mnist_dataset, list(range(10000, 20000))), batch_size=128)

    # loader1 = DataLoader(subset1, batch_size=128, shuffle=False)
    # loader2 = DataLoader(subset2, batch_size=128, shuffle=False)

    # Compute FID between real_loader_1 and real_loader_2
