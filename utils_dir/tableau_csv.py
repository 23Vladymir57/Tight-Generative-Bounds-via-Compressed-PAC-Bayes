#!/usr/bin/env python3
import pandas as pd
from tabulate import tabulate

def display_csv_with_difference(file_path, col1_name, col2_name, new_col_name):
    """
    Affiche le contenu d'un fichier CSV sous forme de tableau avec une colonne supplémentaire
    qui est la différence entre deux colonnes existantes.

    Args:
        file_path (str): Chemin vers le fichier CSV.
        col1_name (str): Nom de la première colonne (ex: "wasserstein_train_mean").
        col2_name (str): Nom de la deuxième colonne (ex: "wasserstein_val_mean").
        new_col_name (str): Nom de la nouvelle colonne (ex: "différence").
    """
    # Charge le fichier CSV
    df = pd.read_csv(file_path)

    # Ajoute une colonne avec la différence entre col2_name et col1_name
    df[new_col_name] = df[col2_name] - df[col1_name]

    # Affiche le contenu sous forme de tableau
    print(tabulate(df, headers='keys', tablefmt='psql', showindex=False))

# =============================================
# Exemple d'utilisation
# =============================================
if __name__ == "__main__":
    # Chemin vers votre fichier CSV (à adapter)
    csv_file = "/home/volodimir/Documents/Generalisation_modèles_gen/results_comparison/wasserstein_embedding_results.csv"

    # Noms des colonnes pour la différence
    col1_name = "wasserstein_train_mean"  # Colonne 3
    col2_name = "wasserstein_val_mean"    # Colonne 5
    new_col_name = "différence"           # Nom de la nouvelle colonne

    # Appel de la fonction
    display_csv_with_difference(csv_file, col1_name, col2_name, new_col_name)
