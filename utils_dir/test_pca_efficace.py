import numpy as np
from scipy.sparse.linalg import svds
from sklearn.utils.extmath import randomized_svd

# Paramètres
dim = 5 * 10**6
q = 20
n = 2

# 1. Initialiser les données sur CPU
S = np.ones(q, dtype=np.float32)
D = np.zeros((dim, q), dtype=np.float32)
D[:q, :q] = np.eye(q, dtype=np.float32)
x = np.random.normal(0, 1, dim).astype(np.float32)
c = np.dot(D.T, x)
x_t = x - np.dot(D, c)
x_t_norm = np.linalg.norm(x_t)

# 2. Construire V sur CPU
V = np.empty((dim, q+1), dtype=np.float32)
V[:dim, :q] = D
V[:dim, -1] = x_t / x_t_norm

# 3. Construire Q sur CPU
Q = np.empty((q + 1, q + 1), dtype=np.float32)
Q[:q, :q] = (n + 1) * S + np.outer(c, c)
Q[-1, :q] = x_t_norm * c.T
Q[:q, -1] = x_t_norm * c
Q[-1, -1] = x_t_norm**2
Q = (n) / ((n + 1)**2) * Q

# 4. Calculer l'EVD de Q sur CPU
Diag, Pass = np.linalg.eigh(Q)
Diag, Pass = Diag.astype(np.float32), Pass.astype(np.float32)

# 5. Calculer D_n sur CPU
D_n = np.dot(V, Pass)

# 6. Trouver l'indice du minimum et supprimer
min_index = np.argmin(Diag)
min_value = Diag[min_index]

# Supprimer l'élément de Diag
Diag_new = np.delete(Diag, min_index)

# Supprimer la colonne de D_n
D_new = np.delete(D_n, min_index, axis=1)

# Affichage des résultats
print("Indice du minimum :", min_index)
print("Valeur du minimum :", min_value)
print("Shape D_new:", D_new.shape)  # (5000000, 100)
print("Shape Diag_new:", Diag_new.shape)  # (100,)
import numpy as np
from scipy.sparse.linalg import svds
from sklearn.utils.extmath import randomized_svd

# Paramètres
dim = 5 * 10**6
q = 100
n = 2

# 1. Initialiser les données sur CPU
S = np.ones(q, dtype=np.float32)
D = np.zeros((dim, q), dtype=np.float32)
D[:q, :q] = np.eye(q, dtype=np.float32)
x = np.random.normal(0, 1, dim).astype(np.float32)
c = np.dot(D.T, x)
x_t = x - np.dot(D, c)
x_t_norm = np.linalg.norm(x_t)

# 2. Construire V sur CPU
V = np.empty((dim, q+1), dtype=np.float32)
V[:dim, :q] = D
V[:dim, -1] = x_t / x_t_norm

# 3. Construire Q sur CPU
Q = np.empty((q + 1, q + 1), dtype=np.float32)
Q[:q, :q] = (n + 1) * S + np.outer(c, c)
Q[-1, :q] = x_t_norm * c.T
Q[:q, -1] = x_t_norm * c
Q[-1, -1] = x_t_norm**2
Q = (n) / ((n + 1)**2) * Q

# 4. Calculer l'EVD de Q sur CPU
Diag, Pass = np.linalg.eigh(Q)
Diag, Pass = Diag.astype(np.float32), Pass.astype(np.float32)

# 5. Calculer D_n sur CPU
D_n = np.dot(V, Pass)

# 6. Trouver l'indice du minimum et supprimer
min_index = np.argmin(Diag)
min_value = Diag[min_index]

# Supprimer l'élément de Diag
Diag_new = np.delete(Diag, min_index)

# Supprimer la colonne de D_n
D_new = np.delete(D_n, min_index, axis=1)

# Affichage des résultats
print("Indice du minimum :", min_index)
print("Valeur du minimum :", min_value)
print("Shape D_new:", D_new.shape)  # (5000000, 100)
print("Shape Diag_new:", Diag_new.shape)  # (100,)
