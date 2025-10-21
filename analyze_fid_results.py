#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    csv_path = "/home/miv09159/u/unet_fm/results_comparison/fid_results.csv"

    # Vérifications préliminaires
    if not os.path.exists(csv_path):
        print(f"❌ Erreur : Le fichier {csv_path} n'existe pas.")
        return
    if os.path.getsize(csv_path) == 0:
        print(f"❌ Erreur : Le fichier {csv_path} est vide.")
        return

    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            print(f"❌ Erreur : Le fichier {csv_path} ne contient aucune donnée.")
            return
    except Exception as e:
        print(f"❌ Erreur lors de la lecture du fichier : {e}")
        return

    # Séparer les lignes "set_a" (empirique) et "validation"
    empirical_df = df[df['split'] != 'validation'].copy()
    validation_df = df[df['split'] == 'validation'].copy()

    if empirical_df.empty or validation_df.empty:
        print("❌ Erreur : Le fichier ne contient pas de données 'set_a' ou 'validation'.")
        return

    # Renommer les colonnes
    empirical_df.rename(columns={'fid_set_a': 'fid_empirique'}, inplace=True)
    validation_df.rename(columns={'fid_validation': 'fid_validation'}, inplace=True)

    # Fusionner les DataFrames
    merged_df = pd.merge(
        empirical_df[['split', 'size', 'model', 'fid_empirique']],
        validation_df[['size', 'model', 'fid_validation']],
        on=['size', 'model'],
        how='left'
    )

    # Calculer l'écart
    merged_df['ecart'] = merged_df['fid_validation'] - merged_df['fid_empirique']

    # Affichage des résultats
    print("=" * 120)
    print(f"{'Modèle':<25} | {'Split':<10} | {'Taille':<10} | {'FID Empirique':<15} | {'FID Validation':<15} | {'Écart (Val - Emp)':<15}")
    print("-" * 120)

    for _, row in merged_df.iterrows():
        print(f"{row['model']:<25} | {row['split']:<10} | {row['size']:<10} | {row['fid_empirique']:<15.2f} | {row['fid_validation']:<15.2f} | {row['ecart']:<15.2f}")

    # Résumé statistique
    print("\n" + "=" * 120)
    print("RÉSUMÉ STATISTIQUE PAR SPLIT")
    print("=" * 120)

    for split in merged_df['split'].unique():
        split_df = merged_df[merged_df['split'] == split]
        print(f"\nSplit: {split}")
        print("-" * 50)
        print(f"Nombre de configurations: {len(split_df)}")
        print(f"FID empirique - Moyenne: {split_df['fid_empirique'].mean():.2f} ± {split_df['fid_empirique'].std():.2f}")
        print(f"Écart (Val - Emp) - Moyenne: {split_df['ecart'].mean():.2f} ± {split_df['ecart'].std():.2f}")

if __name__ == "__main__":
    main()
