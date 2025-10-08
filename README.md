# RefAM: Attention Magnets for Zero-Shot Referral Segmentation

[![arXiv](https://img.shields.io/badge/arXiv-2509.22650-b31b1b.svg)](https://arxiv.org/abs/2509.22650)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://refam-diffusion.github.io/)

Official implementation of **RefAM: Attention Magnets for Zero-Shot Referral Segmentation**.

## 📋 Abstract

> Most existing approaches to referring segmentation achieve strong performance only through fine-tuning or by composing multiple pre-trained models, often at the cost of additional training and architectural modifications. Meanwhile, large-scale generative diffusion models encode rich semantic information, making them attractive as general-purpose feature extractors. In this work, we introduce a new method that directly exploits features, attention scores, from diffusion transformers for downstream tasks, requiring neither architectural modifications nor additional training. To systematically evaluate these features, we extend benchmarks with vision–language grounding tasks spanning both images and videos. Our key insight is that stop words act as attention magnets: they accumulate surplus attention and can be filtered to reduce noise. Moreover, we identify global attention sinks (GAS) emerging in deeper layers and show that they can be safely suppressed or redirected onto auxiliary tokens, leading to sharper and more accurate grounding maps. We further propose an attention redistribution strategy, where appended stop words partition background activations into smaller clusters, yielding sharper and more localized heatmaps. Building on these findings, we develop RefAM, a simple training-free grounding framework that combines cross-attention maps, GAS handling, and redistribution. Across zero-shot referring image and video segmentation benchmarks, our approach consistently outperforms prior methods, establishing a new state of the art without fine-tuning or additional components.


## ✨ Key Features

- 🚀 **Training-free**: No fine-tuning required
- 🎯 **Zero-shot**: Works directly with pre-trained diffusion models
- 🎬 **Multi-domain**: Supports both image and video referring segmentation
- 🔍 **Attention-based**: Exploits attention mechanisms in diffusion transformers
- ⚡ **Efficient**: Direct feature extraction without architectural modifications

## 🔧 Installation

### Prerequisites
- Python 3.10+
- CUDA 12.1+
- Conda (recommended)

## 🚀 Quick Start

### RIOS setup and eval [here](RIOS/README.md).

### RVOS setup and eval [here](RVOS/README.md).

## Acknowledgement
This project is based on [ConceptAttention](https://github.com/helblazer811/ConceptAttention), [Seg4Diff](https://github.com/cvlab-kaist/Seg4Diff), [HybridGL](https://github.com/fhgyuanshen/HybridGL) and [AL-Ref-SAM2](https://github.com/appletea233/AL-Ref-SAM2). Many thanks to the authors for their great works!

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{kukleva2025refam,
  title={RefAM: Attention Magnets for Zero-Shot Referral Segmentation},
  author={Kukleva, Anna and Simsar, Enis and Tonioni, Alessio and Naeem, Muhammad Ferjad and Tombari, Federico and Lenssen, Jan Eric and Schiele, Bernt},
  journal={arXiv preprint arXiv:2509.22650},
  year={2025}
}
```
