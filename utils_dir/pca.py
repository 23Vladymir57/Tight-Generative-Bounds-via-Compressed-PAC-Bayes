import numpy as np  
import torch
import sklearn
from sklearn.decomposition import TruncatedSVD
import cupy as cp
import cupyx.scipy.sparse.linalg
import time
import numpy as np

def is_cupyarray(obj):
    return isinstance(obj, cp.ndarray)

class PCA(): 
    def __init__(self, model,sub_dim):
        """Initialise la classe PCA avec un modèle PyTorch."""
        self.size  = sum(p.numel() for p in model.parameters())
        self.sdim  = sub_dim
        self.mean  = cp.zeros(self.size)
        self.count = 0
        # 1. Construis la diagonale S
        S = cp.zeros(self.sdim)
        S[:self.sdim] = cp.ones(self.sdim)

        # 2. Construis la matrice diagonale D
        D = cp.zeros((self.size, self.sdim))
        D[:self.sdim, :self.sdim] = cp.eye(self.sdim)  # q premières valeurs diagonales à 1, le reste à 0
        self.svd   = (S,D)
    
    
    def update_svd(self,x): 
        """Met à jour la décomposition en valeurs singulières (SVD) de la matrice de variance."""
        x = cp.asarray(x.flatten())
        S,D = self.svd
        dim = self.size
        q = self.sdim
        n = self.count
        c = cp.dot(D.T, x)
        x_t = x - cp.dot(D, c)
        x_t_norm = cp.linalg.norm(x_t)

        # 2. Construire V sur GPU
        V = cp.empty((dim, q+1), dtype=cp.float32)  # Au lieu de float64
        V[:dim, :q] = D
        V[:dim, -1] = x_t / x_t_norm

        # 3. Construire Q sur GPU
        Q = cp.empty((q + 1, q + 1))
        Q[:q, :q] = (n + 1) * S + cp.outer(c, c)
        Q[-1, :q] = x_t_norm * c.T
        Q[:q, -1] = x_t_norm * c
        Q[-1, -1] = x_t_norm**2
        Q = (n) / ((n + 1)**2) * Q

        # 4. Calculer l'EVD de Q sur GPU
        Diag, Pass = cp.linalg.eigh(Q)
        Diag, Pass = Diag.astype(cp.float32), Pass.astype(cp.float32)  # Convertir en float32
        # 5. Calculer D_n sur
        #  GPU
        D_n = cp.dot(V, Pass)

        # 4. Calculer l'EVD de Q sur GPU
        Diag, Pass = cp.linalg.eigh(Q)
        Diag, Pass = Diag.astype(cp.float32), Pass.astype(cp.float32)

        # 5. Trouver l'indice du minimum
        min_index = cp.argmin(Diag)
        min_value = Diag[min_index]

        # Supprimer l'élément de Diag (méthode 1 : indexation)
        S = cp.concatenate([Diag[:min_index], Diag[min_index+1:]])

        # Supprimer la colonne de D_n (méthode 2 : indexation)
        D = cp.concatenate([D_n[:, :min_index], D_n[:, min_index+1:]], axis=1)
        self.svd = (cp.asarray(S), cp.asarray(D))
        

    def update_mean(self,x):
        """Met à jour la moyenne avec un nouvel échantillon par la formule de moyenne en ligne."""
        x = cp.asarray(x.flatten())
        if x.shape[0] != self.size: 
            print("Erreur de shape")
            print(x.shape)
            print("Attendu")
            print(self.size)
        else: 
            x = cp.asarray(x.flatten())
            self.mean  = ((self.count)/(self.count+1))*self.mean + ((1)/(self.count+1))*x
    

    def update_count(self):
        """Incrémente le compteur d'échantillons."""
        self.count += 1
    
    def get_count(self): 
        """Retourne le nombre d'échantillons traités."""
        return self.count

    def get_var(self):
        """Retourne la matrice de variance."""
        return self.var
    
    def get_mean(self):
        """Retourne la moyenne des échantillons."""
        return self.mean
    
    
    def update(self, x): 
        """Met à jour la moyenne, la matrice de variance et le compteur avec un nouvel échantillon."""
        self.update_mean(x)
        self.update_svd(x)
        self.update_count()
    
    def truncation(self,tau=0.95): 
        """Tronque la SVD pour ne garder que les composantes nécessaires pour expliquer 95% de la variance."""

        if self.svd is None: 
            self.update_svd()
        # Trouver le nombre de composantes nécessaires pour expliquer 95% de la variance
        # 1. Calculer le total
        x = self.svd[1]
        total = np.sum(x)

        # 2. Calculer la somme cumulée
        cumsum = np.cumsum(x)

        # 3. Trouver l'indice où cumsum >= tau * total
        threshold = tau * total
        indices = np.where(cumsum >= threshold)[0]

        # 4. Extraire les valeurs jusqu'à cet indice
        if len(indices) > 0:
            idx = indices[0]  # Premier indice où le seuil est atteint
            x_tau = x[:idx + 1]  # Inclure l'élément à l'indice idx
        else:
            x_tau = x  # Cas où aucun élément ne dépasse le seuil (ex: x = [])
        self.svd = (self.svd[0][:len(x_tau)], x_tau, self.svd[2][:, :len(x_tau)])
    
    def get_svd(self): 
        return self.svd