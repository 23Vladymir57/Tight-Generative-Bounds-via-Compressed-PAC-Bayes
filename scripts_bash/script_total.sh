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
python /home/miv09159/u/unet_fm/unet_mnist.py #--config /home/miv09159/flow_matching_mnist/configs/default.yaml --delta 0.5
python /home/miv09159/u/unet_fm/unet_mnist_post.py
python /home/miv09159/u/unet_fm/wasserstein_mnist_gen.py
python /home/miv09159/u/unet_fm/visu_wass_stats.py
python /home/miv09159/u/unet_fm/KL.py