import numpy as np
import pandas as pd

def calculate_expression(d, delta_bar, n):
    """
    Calcule l'expression :
    (d^(3/2) * (delta_bar^2 * (sqrt(n) + 2) + 2 * delta_bar) / (2 * sqrt(n)))^2

    Args:
        d (float): Valeur de d.
        delta_bar (float): Valeur de delta_bar.
        n (int ou float): Valeur de n.

    Returns:
        float: Résultat de l'expression.
    """
    sqrt_n = np.sqrt(n)
    numerator = delta_bar**2 * (sqrt_n + 2) + 2 * delta_bar
    denominator = 2 * sqrt_n
    term = (d ** (3/2)) * numerator / denominator
    return term ** 2

def get_n_from_config(config):
    """
    Extrait la valeur de n à partir d'une configuration.
    Exemple: "50_50_2000" -> n = 0.5 * 2000 = 1000
             "80_20_10000" -> n = 0.8 * 10000 = 8000

    Args:
        config (str): Configuration sous la forme "split_X_Y_Z".

    Returns:
        int: Valeur de n.
    """
    parts = config.split('_')
    if len(parts) < 4:
        raise ValueError(f"Configuration invalide: {config}")

    split_ratio = int(parts[1]) / 100
    total_size = int(parts[3])
    return int(split_ratio * total_size)

def main():
    # Valeurs spécifiques
    d = 784
    delta_bar = 99.2638
    delta = 0.05

    # Charger les distances euclidiennes depuis le fichier CSV
    csv_path = "/home/miv09159/u/unet_fm/results_comparison/euclidean_distances.csv"
    df = pd.read_csv(csv_path)

    # Ajouter une colonne 'n' au DataFrame
    df['n'] = df.apply(lambda row: get_n_from_config(f"split_{row['split']}_{row['size']}"), axis=1)

    # Calculer KL = distance euclidienne / 2
    df['KL'] = df['euclidean_distance'] / 2

    # Calculer log(1/delta)
    log_term = np.log(1 / delta)

    # Calculer l'expression B
    df['B'] = df.apply(lambda row: calculate_expression(d, delta_bar, row['n']), axis=1)

    # Calculer A = KL + log(1/delta)
    df['A'] = df['KL'] + log_term

    # Calculer lambda = sqrt(A / B)
    df['lambda'] = np.sqrt(df['A'] / df['B'])

    # Calculer l'expression finale
    df['final_expression'] = df.apply(
        lambda row: (1 / row['lambda']) * (row['KL'] + log_term + (row['lambda']**2 / 4) * row['B']),
        axis=1
    )

    # Afficher les résultats
    print("Calcul des différentes quantités pour chaque configuration")
    print(f"Pour d = {d}, delta_bar = {delta_bar}, delta = {delta}")
    print("--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    print(f"{'Split':<10} | {'Size':<10} | {'k':<5} | {'n':<10} | {'Distance Euclidienne':<20} | {'KL':<15} | {'log(1/delta)':<15} | {'B':<25} | {'A':<15} | {'lambda':<15} | {'Expression finale':<25}")
    print("--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")

    for _, row in df.iterrows():
        print(f"{row['split']:<10} | {row['size']:<10} | {row['k']:<5} | {row['n']:<10} | {row['euclidean_distance']:<20.4f} | {row['KL']:<15.4f} | {log_term:<15.4f} | {row['B']:<25.4e} | {row['A']:<15.4f} | {row['lambda']:<15.4f} | {row['final_expression']:<25.4e}")

    # Sauvegarder les résultats dans un nouveau fichier CSV
    output_csv = "/home/miv09159/u/unet_fm/results_comparison/final_results.csv"
    df.to_csv(output_csv, index=False)
    print(f"\n✅ Résultats sauvegardés dans {output_csv}")

if __name__ == "__main__":
    main()
