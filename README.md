# Multi-Source Flood Mapping Using Deep Learning Algorithms

A deep learning project on flood-area segmentation using multi-source satellite imagery. The project investigates the use of optical and Synthetic Aperture Radar (SAR) data and evaluates baseline segmentation models alongside two proposed dual-stream architectures.

## Project Overview

Flood mapping from satellite imagery is challenging because optical observations can be affected by cloud cover, while SAR data can contain speckle and complex backscatter patterns. This project explores the use of complementary satellite data sources for semantic segmentation of flooded areas.

The experiments use two datasets:

- **Sen1Floods11** — experiments using Sentinel-1 SAR imagery, including comparisons with combined Sentinel-1 and Sentinel-2 inputs.
- **Sen2GF3Floods** — experiments using Sentinel-2 optical bands together with Gaofen-3 (GF-3) SAR polarisation channels.

The implemented models are U-Net, U-Net++, SegFormer, DualSeg-HR, and DualSeg-RB.

## Repository Structure

```text
Multi-Source-Flood-Mapping-Using-Deep-Learning/
│
├── Dataset_Links.txt
├── README.md
├── README.txt
├── requirements.txt
│
├── modules/
│   ├── DualSeg-HR_Modules.zip
│   ├── DualSeg-RB Modules.zip
│   └── Segformer_Sen2GF3_Modules.zip
│
├── notebooks/
│   ├── 01_Sen1Floods11(All models).ipynb
│   ├── 02_Sen2GF3_UNet 100 epochs.ipynb
│   ├── 03_Sen2GF3_UNet++ epoch 1-60.ipynb
│   ├── 04_Sen2GF3_UNet++ epoch 61-100.ipynb
│   ├── 05_Sen2GF3_Segformer.ipynb
│   ├── 06_DualSegHR.ipynb
│   └── 07_DualSegRB.ipynb
│
└── results/
    ├── README.md
    └── metrics/
        ├── proposed_models_detailed_inference_results.csv
        ├── sen1floods11_implementation_results.csv
        └── sen2gf3_implementation_results.csv
```

## Repository Contents

### `notebooks/`

Contains the Jupyter notebooks used for the experiments:

| Notebook | Experiment |
|---|---|
| `01_Sen1Floods11(All models).ipynb` | Model experiments on Sen1Floods11. |
| `02_Sen2GF3_UNet 100 epochs.ipynb` | U-Net experiment on Sen2GF3Floods. |
| `03_Sen2GF3_UNet++ epoch 1-60.ipynb` | First part of the U-Net++ experiment (epochs 1–60). |
| `04_Sen2GF3_UNet++ epoch 61-100.ipynb` | Continuation of the U-Net++ experiment (epochs 61–100). |
| `05_Sen2GF3_Segformer.ipynb` | SegFormer experiment on Sen2GF3Floods. |
| `06_DualSegHR.ipynb` | Proposed DualSeg-HR experiment. |
| `07_DualSegRB.ipynb` | Proposed DualSeg-RB experiment. |

### `modules/`

Contains ZIP archives of the Python source-code modules for the modular implementations:

- `DualSeg-HR_Modules.zip` — DualSeg-HR implementation.
- `DualSeg-RB Modules.zip` — DualSeg-RB implementation.
- `Segformer_Sen2GF3_Modules.zip` — SegFormer implementation for Sen2GF3Floods.

### `results/`

Contains the implementation evaluation results:

- `sen1floods11_implementation_results.csv` — Sen1Floods11 implementation metrics.
- `sen2gf3_implementation_results.csv` — Sen2GF3Floods implementation metrics for the evaluated models.
- `proposed_models_detailed_inference_results.csv` — detailed inference configurations and metrics for the proposed models.

The CSV files contain the project's implementation results, not paper-reported benchmark values or raw per-epoch training logs. See [`results/README.md`](results/README.md) for details.

### Other files

- `Dataset_Links.txt` — dataset access links and related information.
- `requirements.txt` — Python package dependencies listed for the project.
- `README.txt` — additional project submission and usage information.

## Models

| Model | Role |
|---|---|
| U-Net | Baseline convolutional encoder-decoder segmentation model. |
| U-Net++ | Baseline nested U-Net segmentation model. |
| SegFormer | Transformer-based segmentation baseline. |
| DualSeg-HR | Proposed dual-stream SegFormer architecture with gated fusion, bidirectional cross-attention, and a high-resolution decoder. |
| DualSeg-RB | Proposed dual-stream architecture with reliability-gated fusion and boundary refinement. |

## Implementation Results

The following tables summarise the results obtained in our implementation. Paper-reported results are not included here.

### Sen2GF3Floods

| Model | Accuracy | Precision | Recall | F1-score | mIoU |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.9832 | 0.9435 | 0.8069 | 0.8699 | 0.8759 |
| U-Net++ | 0.9855 | 0.9330 | 0.8542 | 0.8918 | 0.8947 |
| SegFormer | 0.9865 | 0.8829 | 0.9179 | 0.8901 | 0.8933 |
| DualSeg-HR | 0.9886 | 0.9091 | 0.9188 | 0.9139 | 0.9146 |
| DualSeg-RB | 0.9892 | 0.9272 | 0.9083 | 0.9176 | 0.9182 |

DualSeg-RB achieved the highest mIoU (0.9182), F1-score (0.9176), and accuracy (0.9892) among the five implemented models in this evaluation. DualSeg-HR achieved the highest recall (0.9188), while U-Net achieved the highest precision (0.9435).

### Sen1Floods11

These results are from experiments on the hand-labelled subset.

| Model | Input data | IoU | F1-score | Precision | Recall |
|---|---|---:|---:|---:|---:|
| U-Net | Sentinel-1 | 0.6401 | 0.7805 | 0.9070 | 0.6850 |
| U-Net | Sentinel-1 + Sentinel-2 | 0.7669 | 0.8681 | 0.9067 | 0.8577 |
| U-Net++ (ResNet-50) | Sentinel-1 | 0.4994 | 0.6662 | 0.9548 | 0.5175 |
| U-Net++ (ResNet-50) | Sentinel-1 + Sentinel-2 | 0.7639 | 0.8675 | 0.8469 | 0.8890 |

For both evaluated architectures, the combined Sentinel-1 and Sentinel-2 input configuration achieved higher IoU and F1-score than the Sentinel-1-only configuration in these experiments.

## Setup and Usage

### 1. Clone the repository

```bash
git clone https://github.com/kuldeeplohani/Multi-Source-Flood-Mapping-Using-Deep-Learning.git
cd Multi-Source-Flood-Mapping-Using-Deep-Learning
```

### 2. Create a Python environment

Using `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Obtain the datasets

Refer to `Dataset_Links.txt` for dataset access information. The datasets themselves are not included in this repository. Download them from their respective sources and follow the applicable terms of use.

### 5. Run the experiments

Open the relevant notebook from `notebooks/` in Jupyter Notebook or JupyterLab. Update dataset paths and any environment-specific configuration before running the cells.

For the modular implementations, extract the relevant ZIP archive from `modules/` and follow the instructions included with that source package.

> **Environment note:** Deep-learning training may require a compatible GPU and CUDA-enabled PyTorch installation. Check the requirements and configuration of the selected notebook or module before running experiments. The commands above provide a general environment setup; hardware and library compatibility may require additional configuration.

## Reproducibility Notes

- Dataset files are not stored in this repository; use the links in `Dataset_Links.txt`.
- The CSV files contain reported implementation evaluation metrics. They are not raw training histories, checkpoints, or per-image prediction masks.
- Reproducing the reported results may depend on dataset versions, preprocessing, data splits, random seeds, dependency versions, and hardware configuration.

## Author

**Kuldeep Lohani**

This project was independently designed, implemented, and documented by Kuldeep Lohani as part of the MCA programme at the National Institute of Technology Patna.
