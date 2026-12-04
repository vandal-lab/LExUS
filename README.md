# LExUS: LiDAR Outlier Exposure for 3D Unknown Segmentation in Autonomous Driving

🎉 **Published in IEEE Robotics and Automation Letters (RA-L), November 2026** 🎉

Alessandro Marinai, Shyam Nandan Rai, Carlo Masone, Tatiana Tommasi

Official code of LExUS. LExUS fine-tunes Mask4Former3D with outlier exposure: ShapeNet and CODa objects are pasted into the LiDAR scans during training, and the model learns to segment them as unknown.

## Installation

Tested on Ubuntu 22.04 with CUDA 11.8 and GCC 11.

```bash
conda create -n lexus python=3.8 -y
conda activate lexus
pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt

# MinkowskiEngine (needs nvcc and OpenBLAS, e.g. `conda install openblas-devel -c anaconda`)
pip install ninja
git clone https://github.com/NVIDIA/MinkowskiEngine.git && cd MinkowskiEngine
git checkout 02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
python setup.py install --blas_include_dirs=${CONDA_PREFIX}/include --blas=openblas --force_cuda
cd ..

# PyTorch3D
pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.5" --no-build-isolation
```

If MinkowskiEngine fails to build, see the [STU Mask4Former3D README](https://github.com/kumuji/stu_dataset/tree/main/Mask4Former3D).

## Checkpoints

| Checkpoint | Description |
| :--- | :--- |
| [`mask4former_inliers.ckpt`](https://github.com/vandal-lab/LExUS/releases/download/weights/mask4former_inliers.ckpt) | Mask4Former3D trained on inliers only ([STU train set](https://github.com/kumuji/stu_dataset)); training starts from it |
| [`lexus_stu.ckpt`](https://github.com/vandal-lab/LExUS/releases/download/weights/lexus_stu.ckpt) | LExUS, evaluated on STU |
| [`lexus_kitti_other_vehicle.ckpt`](https://github.com/vandal-lab/LExUS/releases/download/weights/lexus_kitti_other_vehicle.ckpt) | LExUS trained without the *other-vehicle* class, evaluated on SemanticKITTI seq. 08 |

```bash
wget -P checkpoints https://github.com/vandal-lab/LExUS/releases/download/weights/mask4former_inliers.ckpt
wget -P checkpoints https://github.com/vandal-lab/LExUS/releases/download/weights/lexus_stu.ckpt
wget -P checkpoints https://github.com/vandal-lab/LExUS/releases/download/weights/lexus_kitti_other_vehicle.ckpt
```

## Data

```
data/
├── stu/
│   ├── train/          # SemanticKITTI 00-07, 09, 10 · Panoptic-CUDAL 30, 31, 32, 34, 36, 40, 41 · STU 201, 206
│   ├── validation/     # SemanticKITTI 08
│   └── test/           # STU 125, 137-153, 169
├── ShapeNetCore.v2/
├── coda_objects/       # created in step 3
└── processed/          # created in step 4
```

1.  Download [SemanticKITTI](http://www.semantic-kitti.org/dataset.html), [Panoptic-CUDAL](https://omnomnom.vision.rwth-aachen.de/data/panoptic-cudal/)  
    and [STU](https://omnomnom.vision.rwth-aachen.de/data/stu-dataset/) as described in the  
    [STU data preparation](https://github.com/kumuji/stu_dataset/tree/main/Mask4Former3D#data-preparation), and arrange the sequences as above:
    
    ```bash
    ln -s /path/to/stu_data data/stu
    ```
    
2.  Download [ShapeNetCore.v2](https://huggingface.co/datasets/ShapeNet/ShapeNetCore):
    
    ```bash
    ln -s /path/to/ShapeNetCore.v2 data/ShapeNetCore.v2
    ```
    
3.  Download the *small* split of [CODa](https://amrl.cs.utexas.edu/coda/) with the [CODa devkit](https://github.com/ut-amrl/coda-devkit)  
    (`python scripts/download_split.py -d <dir> -t split -sp small`) and extract the objects:
    
    ```bash
    python tools/extract_coda_objects.py --coda-root /path/to/CODa_sm --out-dir data/coda_objects
    ```
    
4.  Build the scan databases and occupancy maps (~20 min):
    
    ```bash
    python -m datasets.preprocessing.build_database --data_dir data/stu --save_dir data/processed preprocess
    ```
    

## Training

```bash
bash scripts/train.sh
```

Training starts from `checkpoints/mask4former_inliers.ckpt`. The paper model was trained on 2 GPUs with a batch size  
of 3 per GPU (~23 h on two RTX 4090). Checkpoints are saved in `saved/<experiment_name>/`. To resume an interrupted  
run, use `bash scripts/train.sh general.experiment_name=<experiment_name>`.

## Evaluation

```bash
bash scripts/test_stu.sh                   # STU: point-level and object-level metrics
bash scripts/eval_kitti_other_vehicle.sh   # SemanticKITTI seq. 08, other-vehicle as unknown
```

Both scripts take an optional checkpoint path and experiment name, and write the metrics to `saved/<experiment_name>/`.  
The per-point scores need ~22 GB of disk for STU and ~8 GB for SemanticKITTI.

## Acknowledgements

This code builds on [STU](https://github.com/kumuji/stu_dataset), [Mask4Former](https://github.com/YilmazKadir/Mask4Former)  
and [LiON](https://github.com/Daniellli/LiON). Each dataset keeps its own license; CODa and ShapeNet are for  
non-commercial research use.

## Citation

```bibtex
@article{marinai2026lexus,
  title={LExUS: LiDAR Outlier Exposure for 3D Unknown Segmentation in Autonomous Driving},
  author={Marinai, Alessandro and Rai, Shyam Nandan and Masone, Carlo and Tommasi, Tatiana},
  journal={IEEE Robotics and Automation Letters},
  year={2026},
  publisher={IEEE}
}
```