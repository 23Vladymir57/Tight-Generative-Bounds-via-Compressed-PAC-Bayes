#!/bin/bash
#SBATCH --job-name=test_python_7.1.2
#SBATCH -t 15-0
#SBATCH -p GPU-SHORT,GPU-MEDIUM,GPU,GPU-DEPINFO
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=16G
#SBATCH --output=test_python_%j.out
#SBATCH --error=test_python_%j.err
#SBATCH --mail-user=volodimir.mitarchuk@univ-st-etienne.fr
#SBATCH --mail-type=FAIL
#SBATCH --gres=gpu:1


# Activer l'environnement Conda
source /home/miv09159/u/unet_venv/bin/activate
# Utiliser le Python de Conda
python /home/miv09159/u/unet_fm/unet_mnist_splits.py 
python /home/miv09159/u/unet_fm/unet_mnist_post_splits_k.py 
python /home/miv09159/u/unet_fm/gen_images_all_models.py