#!/bin/bash
#$ -q gpu@@lucy_a40
#$ -l gpu_card=1
#$ -N ha-t130
#$ -j y
#$ -o logs/
export CUDA_DEVICE_ORDER=PCI_BUS_ID
P=/groups/xzhang33/tguo2taicheng/envs/verl08/bin/python
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  SGE_HGR_gpu_card=$SGE_HGR_gpu_card"
nvidia-smi --query-gpu=index,driver_version --format=csv,noheader
$P - <<EOF
import torch, os
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
try:
    torch.cuda.init()
except Exception as e:
    print("cuda init error:", e)
import ctypes
try:
    ctypes.CDLL("libcuda.so.1")
    print("libcuda.so.1 loads")
except OSError as e:
    print("libcuda load fail:", e)
EOF
$P -c "import torch; print(torch.cuda.device_count())" 2>&1 | tail -3
