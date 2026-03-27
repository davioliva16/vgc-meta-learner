set -e  # Exit immediately on error
 
ENV_NAME="pytorch-dev"
PYTHON_VERSION="3.11"
 
echo "============================================================"
echo " Creating conda environment: $ENV_NAME (Python $PYTHON_VERSION)"
echo "============================================================"
 
# Create environment
conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
 
# Activate
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
 
echo ""
echo "------------------------------------------------------------"
echo " Installing PyTorch with CUDA 13.0 (latest stable)"
echo "------------------------------------------------------------"
 
# PyTorch with CUDA 13.0 — from the official PyTorch channel
pip install torch torchvision
 
echo ""
echo "------------------------------------------------------------"
echo " Installing data science packages"
echo "------------------------------------------------------------"
 
pip install numpy pandas matplotlib tqdm
 
echo ""
echo "------------------------------------------------------------"
echo " Verifying installation"
echo "------------------------------------------------------------"
 
python - <<'EOF'
import torch
import numpy, pandas, matplotlib
 
print(f"PyTorch   : {torch.__version__}")
print(f"CUDA avail: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA ver  : {torch.version.cuda}")
    print(f"GPU       : {torch.cuda.get_device_name(0)}")
print(f"NumPy     : {numpy.__version__}")
print(f"Pandas    : {pandas.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")
EOF
 
echo ""
echo "============================================================"
echo " Done! Activate your environment with:"
echo "   conda activate $ENV_NAME"
echo "============================================================"