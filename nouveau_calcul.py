import torch
import numpy as np

# ======================
# CONFIGURATION
# ======================
CONFIG = {
    "model_path_1": "/home/volodimir/Téléchargements/model_epoch_9.pt",
    "model_path_2": "/home/volodimir/Téléchargements/model_pretrain_epoch_9.pt",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    # Paramètres pour la borne PAC-Bayes
    "DELTA": 28,
    "n": 30000,
    "delta": 0.05,
}

# ======================
# FONCTIONS UTILITAIRES
# ======================
def vectorize_state_dict(state_dict):
    """Vectorise un state_dict en un seul vecteur numpy."""
    return torch.cat([v.flatten() for v in state_dict.values()]).cpu().numpy()

def calculate_bound(KL, DELTA, n, delta):
    """Calcule la borne PAC-Bayes théorique."""
    A = KL - np.log(delta)
    B = (DELTA**2) / (4 * n)
    LAMBDA = np.sqrt(A / B)
    BOUND = A / LAMBDA + LAMBDA * B
    return BOUND, LAMBDA

# ======================
# CHARGEMENT DES PARAMÈTRES (avec map_location='cpu')
# ======================
print("Chargement des paramètres des modèles...")
state_dict_1 = torch.load(CONFIG["model_path_1"], map_location=torch.device('cpu'))
state_dict_2 = torch.load(CONFIG["model_path_2"], map_location=torch.device('cpu'))

# ======================
# VECTORISATION DES PARAMÈTRES
# ======================
params1 = vectorize_state_dict(state_dict_1)
params2 = vectorize_state_dict(state_dict_2)

# ======================
# CALCUL DE LA DISTANCE EUCLIDIENNE
# ======================
distance = np.linalg.norm(params2 - params1)
KL = 2 * distance  # Approximation : KL = 2 * distance euclidienne

# ======================
# CALCUL DE LA BORNE PAC-BAYES
# ======================
BOUND, LAMBDA = calculate_bound(
    KL, CONFIG["DELTA"], CONFIG["n"], CONFIG["delta"]
)

# ======================
# AFFICHAGE DES RÉSULTATS
# ======================
print(f"Nombre total de paramètres : {len(params1)}")
print(f"Distance euclidienne entre les deux jeux de paramètres : {distance:.4f}")
print(f"Valeur de KL (2 * distance) : {KL:.4f}")
print(f"Valeur de LAMBDA : {LAMBDA:.4f}")
print(f"Borne PAC-Bayes théorique : {BOUND:.4f}")
