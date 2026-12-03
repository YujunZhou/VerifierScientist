#!/bin/bash
#$ -q gpu@@lucy_a40
#$ -l gpu_card=1
#$ -N ha-drv
#$ -j y
#$ -o logs/
nvidia-smi --query-gpu=driver_version,name,compute_cap --format=csv
nvidia-smi | head -4
