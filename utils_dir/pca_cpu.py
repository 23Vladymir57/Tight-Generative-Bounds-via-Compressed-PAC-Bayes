import numpy as np
from scipy.linalg import eigh

def is_numpy_array(obj):
    return isinstance(obj, np.ndarray)

class PCA:
    def __init__(self, model, sub_dim):
        """Initialise la classe PCA avec un modèle PyTorch."""
        self.size = sum(p.numel() for p in model.parameters())
        self.sdim = sub_dim
        self.mean = np.zeros(self.size, dtype=np.float32)
        self.count = 0
        # 1. Construis la diagonale S (valeurs singulières)
        S = np.zeros(self.sdim, dtype=np.float32)
        S[:self.sdim] = np.ones(self.sdim, dtype=np.float32)
        # 2. Construis la matrice D (vecteurs singuliers)
        D = np.zeros((self.size, self.sdim), dtype=np.float32)
        D[:self.sdim, :self.sdim] = np.eye(self.sdim, dtype=np.float32)
        self.svd = (S, D)

    def update_svd(self, x):
        """Met à jour la décomposition en valeurs singulières (SVD) de la matrice de variance."""
        x = np.asarray(x.flatten(), dtype=np.float32)
        S, D = self.svd
        dim = self.size
        q = self.sdim
        n = self.count
        c = np.dot(D.T, x)
        x_t = x - np.dot(D, c)
        x_t_norm = np.linalg.norm(x_t)

        # 2. Construire V
        V = np.empty((dim, q + 1), dtype=np.float32)
        V[:dim, :q] = D
        V[:dim, -1] = x_t / x_t_norm

        # 3. Construire Q
        Q = np.empty((q + 1, q + 1), dtype=np.float32)
        Q[:q, :q] = (n + 1) * np.diag(S) + np.outer(c, c)
        Q[-1, :q] = x_t_norm * c.T
        Q[:q, -1] = x_t_norm * c
        Q[-1, -1] = x_t_norm**2
        Q = (n) / ((n + 1)**2) * Q

        # 4. Calculer l'EVD de Q
        Diag, Pass = eigh(Q)
        Diag, Pass = Diag.astype(np.float32), Pass.astype(np.float32)

        # 5. Mettre à jour D_n
        D_n = np.dot(V, Pass)

        # 6. Trouver l'indice du minimum
        min_index = np.argmin(Diag)
        S_new = np.concatenate([Diag[:min_index], Diag[min_index+1:]])
        D_new = np.concatenate([D_n[:, :min_index], D_n[:, min_index+1:]], axis=1)

        self.svd = (S_new, D_new)

    def update_mean(self, x):
        """Met à jour la moyenne avec un nouvel échantillon."""
        x = np.asarray(x.flatten(), dtype=np.float32)
        if x.shape[0] != self.size:
            raise ValueError(f"Erreur de shape: attendu {self.size}, obtenu {x.shape[0]}")
        self.mean = ((self.count)/(self.count+1)) * self.mean + (1/(self.count+1)) * x

    def update_count(self):
        """Incrémente le compteur d'échantillons."""
        self.count += 1

    def get_count(self):
        """Retourne le nombre d'échantillons traités."""
        return self.count

    def get_mean(self):
        """Retourne la moyenne des échantillons."""
        return self.mean

    def update(self, x):
        """Met à jour la moyenne, la SVD et le compteur avec un nouvel échantillon."""
        self.update_mean(x)
        self.update_svd(x)
        self.update_count()

    def truncation(self, tau=0.95):
        """
        Tronque la SVD pour ne garder que les composantes nécessaires pour expliquer `tau`% de la variance.
        Retourne le nombre de composantes conservées.
        """
        S, D = self.svd
        total = np.sum(S)
        cumsum = np.cumsum(S)
        threshold = tau * total
        idx = np.where(cumsum >= threshold)[0]
        if len(idx) > 0:
            idx = idx[0]  # Premier indice où le seuil est atteint
            S_tau = S[:idx + 1]
            D_tau = D[:, :idx + 1]
            self.svd = (S_tau, D_tau)
            return idx + 1
        else:
            return 0

    def get_svd(self):
        """Retourne la SVD actuelle (valeurs singulières et vecteurs)."""
        return self.svd
