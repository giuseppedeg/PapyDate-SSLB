# PapyDate-SSLB: A Self-Supervised Learning Benchmark for Papyri Dating

**PapyDate-SSLB** is a machine learning framework designed to estimate the date of ancient Greek papyrus manuscripts. By combining state-of-the-art computer vision tools like **Segment Anything (SAM)** with **Self-Supervised Learning (SSL)**, this project aims to create a robust benchmark for paleographic dating.

## 🚀 Pipeline Overview

The project implements a 3-step pipeline to move from raw digitized fragments to precise temporal estimations:

1.  **Semantic Segmentation**: Utilizing the [Segment Anything Model (SAM) by Meta AI](https://github.com) to generate high-precision masks, isolating the papyrus from the background noise.
2.  **Smart Patching**: Automatically extracting informative patches focused exclusively on the intersection of papyrus texture and Greek ink.
3.  **SSL Pre-training**: Training a backbone (e.g., ViT or ResNet) using Self-Supervised methods (like [DINO](https://github.com) or [MAE](https://github.com)) to learn visual features of ancient handwriting without needing exhaustive labels.

## 📊 Dataset
This benchmark is built upon the **Papy-Date** dataset (ADD_LINK), which contains thousands of digitized Greek papyri with associated metadata.

## 🛠️ Installation & Usage

```bash
git clone https://github.com/UPDATE_LINK
cd PapyDate-SSLB
pip install -r requirements.txt
