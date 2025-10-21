import torch
import torch.nn.functional as F
from torch import autograd

def estimate_lipschitz(model, input_shape=(1, 28, 28), num_iter=100, num_samples=10):
    """
    Estime la constante de Lipschitz d'un modèle par power iteration.

    Args:
        model: Le modèle PyTorch (DeepConvVectorField).
        input_shape: Forme de l'entrée (ex: (1, 28, 28) pour MNIST).
        num_iter: Nombre d'itérations de power iteration.
        num_samples: Nombre d'échantillons pour l'estimation.

    Returns:
        lipschitz_estimate: Estimation de la constante de Lipschitz.
    """
    model.eval()
    device = next(model.parameters()).device
    max_lipschitz = 0.0

    with torch.no_grad():
        for _ in range(num_samples):
            # Génère une entrée aléatoire et un temps aléatoire
            x = torch.randn(1, *input_shape, device=device, requires_grad=True)
            t = torch.rand(1, 1, 1, 1, device=device)

            # Initialise un vecteur aléatoire pour la power iteration
            v = torch.randn_like(x)

            for _ in range(num_iter):
                # Calcule la Jacobienne^T * v
                jvp = autograd.grad(
                    outputs=model(x, t).sum(),
                    inputs=x,
                    create_graph=False,
                    retain_graph=False,
                    grad_outputs=v
                )[0]

                # Calcule la Jacobienne * (Jacobienne^T * v)
                jtjv = autograd.grad(
                    outputs=model(x, t).sum(),
                    inputs=x,
                    create_graph=False,
                    retain_graph=False,
                    grad_outputs=jvp
                )[0]

                # Met à jour v et calcule la norme
                v = jtjv / jtjv.norm()
                lipschitz = (jvp * v).sum().sqrt().item()
                max_lipschitz = max(max_lipschitz, lipschitz)

    return max_lipschitz
