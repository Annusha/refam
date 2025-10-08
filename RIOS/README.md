# Referral Image Object Segmentation with RefAM


## 🔧 Installation

### Prerequisites
- Python 3.10+
- CUDA 12.1+
- Conda (recommended)

### Setup

```bash
conda create -n refam-env python=3.10
conda activate refam-env
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -q diffusers==0.32.2 transformers accelerate einops timm xformers
pip install -q matplotlib pillow numpy opencv-python spacy
pip install -q git+https://github.com/facebookresearch/segment-anything.git
python -m spacy download en_core_web_lg
```
**Download SAM checkpoint (RIOS)**
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O checkpoints/sam_vit_h_4b8939.pth
```

## 🚀 Quick Start

### RIOS Notebook
[Notebook](demo_RIOS.ipynb)

### Dataset
1. **HybridGL Data**: Follow the setup instructions [here](https://github.com/fhgyuanshen/HybridGL/tree/main?tab=readme-ov-file#dataset).
2. **COCO Captions**: Download the annotations [here](http://images.cocodataset.org/annotations/annotations_trainval2014.zip). Then, `captions_train2014.json` and `captions_val2014.json` should be placed in the `./refer/data/` directory.

### Evaluation on RefCOCO/+/g

```bash
$ python eval_concept.py --dataset "refcoco" --split "testA"
```
