import cupy as cp
import cupyx.scipy.sparse.linalg
import time
import numpy as np



# Paramètres
dim = 5 * 10**6
q = 20
n = 2

# 1. Initialiser les données sur GPU
S = cp.ones(q)
D = cp.zeros((dim, q))
D[:q, :q] = cp.eye(q)
x = cp.random.normal(0, 1, dim)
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
Diag_new = cp.concatenate([Diag[:min_index], Diag[min_index+1:]])

# Supprimer la colonne de D_n (méthode 2 : indexation)
D_new = cp.concatenate([D_n[:, :min_index], D_n[:, min_index+1:]], axis=1)
print("Done")

