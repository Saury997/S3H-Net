# S3H-Net for Medical Image Segmentation

> **Paper Title:** S3H-Net: Injecting Hybrid Semantic-Spatial Guidance via Superpixel Hypergraphs for Medical Image Segmentation
> 
> **Conference:** MICCAI 2026 (Submission ID: 2653)
> 
> **Status:** 🟢 Accept

<div>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python"></a> <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a> <a href="https://www.pytorchlightning.ai/"><img src="https://img.shields.io/badge/Lightning-2.5-792DE4?logo=lightning&logoColor=white" alt="Lightning"></a> <a href="https://conferences.miccai.org/2026/"><img src="https://img.shields.io/badge/MICCAI-2026-FFD700?logo=brain&logoColor=black" alt="MICCAI 2026"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</div>

## 📢 News
- **[2026-02-27]** 📝 Paper submitted to MICCAI 2026.
- **[2026-06-13]** 🎉 **Accept!** Our paper has been accepted to MICCAI 2026!
- **[2026-07-22]** 📦 The address of the dataset cloud drive has been updated.

---

## **📖** Overview
This repository contains the official PyTorch implementation of **S3H-Net**, a novel architecture designed to push the boundaries of medical image segmentation by integrating **Superpixel-based Semantic-Spatial Hypergraphs**.

Accurate medical image segmentation is often hindered by complex geometries and blurred boundaries. While graph-based methods have gained popularity, they often suffer from semantic ambiguity due to fixed-patch nodes and limited global context injection. S3H-Net overcomes these bottlenecks through a boundary-aware and multi-scale reasoning approach.

**Key Contributions:**

- **🌟 Boundary-Aware Node Construction:** Unlike traditional patch-based methods, we utilize the **Simple Linear Iterative Clustering (SLIC)** algorithm for node construction. This ensures strict alignment with target contours and preserves **semantic purity** by avoiding the mixing of heterogeneous features.
- **🧠 Hybrid Semantic-Spatial Hypergraph (HSSH):** We introduce a parallel **Semantic Encoder** built on HSSH blocks. This component captures high-order, multi-scale semantic guidance continuously across the network, rather than being restricted to bottlenecks.
- **🔌 Cross-Covariance Semantic Injection (CCSI):** To bridge the gap between non-local hypergraph topology and local CNN features, the **CCSI module** leverages inter-channel attention to effectively inject reasoned global context into local features.
- **🏆 State-of-the-Art Performance:** S3H-Net has been extensively validated across **five medical imaging modalities**, consistently outperforming current SOTA methods in both accuracy and robustness. 

## 🏗️ Framework Architecture
<div align="center">
  <img src="assets/framework.png" alt="Framework Architecture" width="800"/>
  <br>
  <em>S3H-Net employs a dual-branch design, which parallels a standard CNN backbone with a Semantic Encoder based on HSSH blocks. The Semantic Encoder captures high-order semantic correlations, which are then hierarchically injected through the CCSI module to dynamically rectify local pixel-wise features.</em>
</div>


---

## 📊 Results & Visualization

### 1. Quantitative Comparison
<div align="center">
  <img src="assets/quantitative_comparison.png" alt="Qualitative Results" width="900"/>
  <br>
</div>

### 2. Qualitative Results
<div align="center">
  <img src="assets/qualitative_results.png" alt="Qualitative Results" width="900"/>
  <br>
  <em>Qualitative comparison of our S3H-Net with other SOTA methods. Oversegmented areas are marked in red, and under-segmented areas are marked in green.</em>
</div>

---

## 📦 Dataset Preparation

### 1. Download Datasets
We conduct comprehensive experiments on **six public datasets** across **five medical imaging modalities**:

| Dataset               | Modality   | Target Structure |     Samples      |                           Download                           |
| :-------------------- | :--------- | :--------------: | :--------------: | :----------------------------------------------------------: |
| **CVC-ClinicDB**      | Endoscopy  |      Polyp       |       612        | [Official Link](https://polyp.grand-challenge.org/CVCClinicDB/) |
| **ETIS-LaribPolypDB** | Endoscopy  |      Polyp       |       196        |                 [Kaggle](https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb)                  |
| **ISIC2018**          | Dermoscopy |   Skin Lesion    |      2,593       | [Official Link](https://challenge.isic-archive.com/data/#2018) |
| **USG**               | Ultrasound |      Breast Cancer      |       252        | [Official Link](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) |
| **DSB2018**           | Microscopy |      Nuclei      |       670        |                       [Kaggle](https://www.kaggle.com/competitions/data-science-bowl-2018/data)                       |
| **PROMISE12**         | MRI        |     Prostate     | 80 (2172 slices) |                       [Official Link](https://promise12.grand-challenge.org/)                       |
> [!TIP]
> **Download Propressed Data**: You can also download the data files we have collected on [<u>Quark Cloud Drive</u>](https://pan.quark.cn/s/88b9d5dd061e). All you need to do is replace the `datasets` directory.

### 2. Directory Structure
Please arrange your project directory as follows:

```text
Project_Root/
├── datasets/
│   ├── Dataset_A/
│   │   ├── images/       # Raw images (.tif, .png, etc.)
│   │   └── masks/        # Ground truth masks
│   └── Dataset_B/
│       ├── images/
│       └── masks/
├── configs/
│	├── default.yaml	  # Default setting of our model
│	└── PROMISE_split.json
├── checkpoints/          # Pre-trained weights
├── runs/                 # Logging files
├── outputs/			  # Output predictions
├── src/                  # Source code
├── requirements.txt
├── test.py
└── train.py
```
**Default Splitting Strategy:**
All datasets were split into Training, Validation, and Test sets with a ratio of `8:1:1`, except for `PROMISE12`. For `PROMISE12`, we strictly adhered to the official challenge split provided in `PROMISE_split.json`.

**Custom Splitting:**
If you wish to customize the data partitioning, simply create a JSON configuration file (e.g., `my_split.json`) with the following structure:

```json
{
  "train": [
    "001.png",
    "002.png",
    "... (list all training filenames)"
  ],
  "val": [
    "009.png",
    "... (list all validation filenames)"
  ],
  "test": [
    "010.png",
    "... (list all test filenames)"
  ]
}
```
Then, specify this file in your configuration (default.yaml) or via command line arguments.
>[!WARNING]
>**Filename Consistency**: When using our code, the filename of the input image must exactly >match the filename of its corresponding ground truth mask.
>
>- ✅ Correct: images/001.png ↔ masks/001.png
>- ❌ Incorrect: images/001.png ↔ masks/001_mask.png
>
>Mismatched filenames will result in data loading errors or incorrect pairing.
## 🛠️ Environment Setup
We recommend using Python 3.10+ and PyTorch 2.0+. Our implementation is built on [PyTorch Lightning](https://lightning.ai/), a high-level framework that eliminates boilerplate code to let you focus on research logic while natively supporting scalable multi-GPU training and rigorous reproducibility.

```bash
# Step 1: Create a new isolated environment named 'S3H_Net' with Python 3.12
conda create -n S3H_Net python=3.12 -y

# Step 2: Activate the environment
conda activate S3H_Net

# Step 3: Install PyTorch & Lightning Core
# This ensures CUDA compatibility. Adjust 'cu118' based on your GPU driver.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install lightning==2.5

# Step 4: Install remaining project dependencies
pip install -r requirements.txt
```
> [!IMPORTANT]
> **Reproducibility & Seed:** All results in this work were generated using the random seed **[`3407`](https://arxiv.org/abs/2109.08203)**. Our code defaults to this seed to ensure exact reproducibility of the reported metrics. If you modify the seed, slight performance variations may occur.
## ⚡ Quick Start

### 0. Parameter Configuration

Our project includes a comprehensive default configuration file: **`configs/default.yaml`**. It covers all essential settings, including:

- 🎲 **Random Seed** (Default: `3407` for reproducibility)
- 📂 **Dataset Paths** & Preprocessing parameters
- 🏗️ **Model Architecture** hyperparameters
- 🚀 **Training Settings** (optimizer, learning rate, epochs, early stopping)
- 📝 **Logging & Checkpoint** saving paths
>[!NOTE]
>**Ready to Use**: The provided `default.yaml` is pre-configured and ready for immediate execution. You can directly run the training scripts without modification unless you intend to customize specific hyperparameters or switch datasets.

###  1. Training

To train the model from scratch:
```bash
python train.py --config configs/default.yaml
```
> [!TIP]
> **Visualize Results**: PyTorch Lightning integrate **TensorBoard** for logging. While training is running (or after), launch the dashboard with:
>
> ```bash
> tensorboard --logdir=runs
> ```
> Then visit `http://localhost:6006` in your browser.
### 2. Evaluation / Inference
To evaluate the trained model:
```bash
python test.py --config configs/default.yaml --ckpt_path checkpoints/best.ckpt
```
Output Details:

- 🖨️ **Metrics**: Evaluation metrics (e.g., DSC, HD95) will be printed directly to the terminal.
- 🖼️ **Visualizations**: Segmentation results for the test set will be saved automatically to the `outputs/` directory.

---

## 📖 Citation
If you find this work useful for your research, please cite our paper:

**S³H-Net: Injecting Hybrid Semantic-Spatial Guidance via Superpixel Hypergraphs for Medical Image Segmentation**  
Zongjian Yang, Lanxiang Ma, Zeli Gao, Yuqi Zhang, Jiquan Ma  
*Medical Image Computing and Computer Assisted Intervention (MICCAI), 2026*

```bibtex
@InProceedings{yangS3Hnet,
  author="Yang, Zongjian and Ma, Lanxiang and Gao, Zeli and Zhang, Yuqi and Ma, Jiquan",
  title="S$^3$H-Net: Injecting Hybrid Semantic-Spatial Guidance via Superpixel Hypergraphs for Medical Image Segmentation",
  booktitle="Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026",
  year="2027",
  publisher="Springer Nature Switzerland",
  address="Cham",
  pages="529--539",
  isbn="978-3-032-38082-1"
}

```

## 🙏 Acknowledgements
This repo is based in part on the works of [SSN-PyTorch](https://github.com/perrying/ssn-pytorch), [HGNN](https://github.com/iMoonLab/HGNN) and [ViHGNN](https://github.com/VITA-Group/ViHGNN) for their open-source code. We thank the authors for their valuable contributions, which inspired and guided our implementation.





