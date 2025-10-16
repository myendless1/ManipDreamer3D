## Quick installation

### Install CUDA toolkit 11.8
```bash
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
bash cuda_11.8.0_520.61.05_linux.run --toolkit --silent --override --installpath=/usr/local/cuda-11.8
echo "
function cu118(){
    export PATH=/usr/local/cuda-11.8/bin:/usr/local/cuda-11.8:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
    export CUDA_HOME=/usr/local/cuda-11.8
}
" >> ~/.bashrc
```

```bash
conda create -n md3d python=3.10 -y
conda activate md3d
pip install uv -i https://pypi.tuna.tsinghua.edu.cn/simple
export UV_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple/"
# first install sam2 then install other packages
uv pip install git+https://github.com/facebookresearch/sam2.git
pip install torch==2.1.2+cu118 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
CUDA_HOME=/usr/local/cuda-11.8 uv pip install -e . --no-build-isolation
CUDA_HOME=/usr/local/cuda-11.8 uv pip install -r requirements.txt
```
install NKSR
```bash
git clone https://github.com/nv-tlabs/NKSR.git && cd NKSR
CUDA_HOME=/usr/local/cuda-11.8 uv pip install --no-build-isolation package/
cd ..
```
install SimplerEnv for octo model
```bash
git clone https://github.com/simpler-env/SimplerEnv --recurse-submodules
cd SimplerEnv
uv pip install -r SimplerEnv/requirements_full_install.txt
cd ManiSkill2_real2sim
uv pip install .
cd ..
uv pip install .
pip install --upgrade "jax[cuda11_pip]==0.4.20" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```
resolve libvulkan.so.1
```bash
conda install conda-forge::libvulkan-loader -y
```

### Set environment variables
make a file that contains necessary environment variables, e.g., `env.sh`, use `source env.sh` to make these variables take effect.
```bash
export USER_ROOT="/path/to/your/workspace"
conda activate md3d

# maybe add proxy

export PATH=/usr/local/cuda-11.8/bin:$PATH 
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH 
```
### Download models
```bash
### Download GroundingDino
mkdir -p manipdreamer3d/weights
wget -q https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth -O manipdreamer3d/weights/groundingdino_swint_ogc.pth
# ### Download SAM
# wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O manipdreamer3d/weights/sam_vit_h_4b8939.pth
```