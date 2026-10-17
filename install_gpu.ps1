#!/bin/bash
# Install PyTorch with CUDA 11.8 support
echo "Uninstalling CPU-only PyTorch..."
pip uninstall torch torchvision torchaudio -y

echo "Installing PyTorch with CUDA 11.8 support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo "Verifying installation..."
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
