# Requirements
* Python 3.6
* PyTorch install = 1.4.0
* torchvision
* CUDA 10.1
* Other dependencies: scipy, pandas, numpy
* Apex with CUDA extension

```
// install Apex with CUDA extension
// from https://github.com/facebookresearch/swav/issues/18#issuecomment-748123838

git clone "https://github.com/NVIDIA/apex"
cd apex
git checkout 4a1aa97e31ca87514e17c3cd3bbc03f4204579d0
python setup.py install --cuda_ext

python -c 'import apex; from apex.parallel import LARC' # should run and return nothing
python -c 'import apex; from apex.parallel import SyncBatchNorm; print(SyncBatchNorm.__module__)' # should run and return apex.parallel.optimized_sync_batchnorm
```

# Pre-train model
<img alt="SwAVpaper" src="https://user-images.githubusercontent.com/50789540/160513031-5c4e4d5e-3aa6-4216-a63b-62a52603c182.png" width="300">
<img alt="SwAVpaper" src="https://user-images.githubusercontent.com/50789540/160513193-ab454cbc-3f29-4dfa-8c6d-7438643332e2.png" width="500">


# How to training
1. Set hyper paremeter in main_swav_TL_ver.py (--pretrained, --data_path, --epochs, --batch_size)
2. Run with "python -m torch.distributed.launch --nproc_per_node=2 main_swav_TL_ver.py"
