# ECA-FVD

This repository contains the source code for our scientific research project. The project focuses on fake news detection by leveraging a multi-modal approach (Visual, Audio, and Text). 

**ECA-FVD** is developed based on the **CA_FVD** model architecture, with significant improvements introduced to enhance detection accuracy and robustness.

## Project Overview

This project aims to detect manipulated videos by analyzing inconsistencies across three modalities:
1.  **Visual:** Frame-level features.
2.  **Audio:** Audio emotion and spectral features.
3.  **Text:** Semantic content extracted from video transcripts.

### Key Improvements over CA_FVD
We have optimized the original CA_FVD architecture by:
-   **Tri-Modal Interaction:** Introducing a dedicated interaction layer to capture complex correlations between Visual, Audio, and Text features simultaneously.
-   **Refined Fusion Mechanism:** A weighted fusion strategy that combines co-attention outputs (Audio-Text, Visual-Text, Visual-Audio) with global tri-modal features for the final classification.

## Installation

### Step-by-Step Setup

1.  **Clone the repository:**
    ```bash
    git clone ...
    cd ECA-FVD
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # Create virtual environment
    python -m venv venv

    # Activate (Windows)
    venv\Scripts\activate

    # Activate (Linux/Mac)
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    python -m pip install -r requirements.txt
    ```

4.  **Install PyTorch (CUDA 12.4):**
    ```bash
    pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
    ```

## Data Preparation

The model supports two datasets: `fakett` and `fakesv`.
Ensure your data is organized as follows:

```
data/
├── FakeTT/
│   └── data-split/
│       ├── vid_time3_train.txt
│       ├── vid_time3_test.txt
│       └── vid_time3_val.txt
└── FakeSV/
    └── ...
```

## Usage

### Training

To train the model on the `fakett` dataset:

```bash
python main.py --dataset fakett --mode train --epoches 20 --batch_size 128 --early_stop 5 --gpu 0 --lr 0.00005 --alpha 0.08 --beta 0.07
```

**Parameters:**
-   `--dataset`: Dataset to use (`fakett` or `fakesv`).
-   `--mode`: Execution mode (`train` or `inference_test`).
-   `--epoches`: Number of training epochs.
-   `--batch_size`: Batch size.
-   `--lr`: Learning rate.
-   `--gpu`: GPU ID to use.

### Inference / Testing

To test a trained model using a specific checkpoint:

```bash
python main.py --dataset fakett --mode inference_test --inference_ckp ./checkpoints/fakett/YOUR_CHECKPOINT_NAME
```

## Contributors

This project is a result of collaborative research by our team.

---
*Note: This project is for research purposes.*
