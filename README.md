# Plant Severity Detection

This project implements a pipeline for detecting plant disease severity using deep learning. It includes a complete data processing workflow from downloading raw data to training and evaluating models.

## Installation

1. Clone this repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Data Pipeline

To verify the integrity and quality of the data, this project uses a multi-step pipeline. Run the scripts in the following order:

### 1. Download Data
Downloads the "New Plant Diseases Dataset" from Kaggle.
```bash
python download.py
```

### 2. Join & Reorganize
Standardizes the dataset structure by merging nested folders into a clean `raw_dataset/` directory with `train` and `valid` splits.
```bash
python joiner.py
```

### 3. Resize Images
Resizes all images to 224x224 pixels for consistent model input. The output is saved to `resized_dataset/`.
```bash
python resizer.py
```

### 4. Isolate Leaves
Uses the Segment Anything Model 2 (SAM2) to remove backgrounds and isolate the leaf content. This ensures the model focuses on the plant tissue rather than the background.
**Output:** `isolated_dataset/`
```bash
python isolater.py
```

### 5. Group Duplicates
Identifies and groups images that are augmentations of the same original leaf (based on UUID patterns in filenames).
**Output:** `grouped_dataset/`
```bash
python group_duplicates.py
```

### 6. Filter Duplicates
Selects a single representative image from each group to remove redundancy and prevent data leakage between train/validation sets.
**Output:** `filtered_dataset/`
```bash
python filter_duplicates.py
```

### Final Dataset
The final, clean dataset used for training is located in:
```
filtered_dataset/
├── train/
└── valid/
```

## Training Models

Once the data is ready, you can train the models using the provided scripts and notebooks:

*   **Weakly Supervised Training**:
    Run the main training script to train the severity detection model.
    ```bash
    python WSSS_training.py
    ```

*   **From Scratch Training**:
    Open and run `from_scratch.ipynb` to train a custom CNN model from scratch.

*   **Pretrained Models (Transfer Learning)**:
    Open and run `pretrained.ipynb` to fine-tune models like MobileNetV2 or ResNet18 on the dataset.

## Outputs

The system generates the following outputs:

### 1. Trained Models
Saved model weights (`.pth` files) are stored in the root or `cam_models/` directory:
*   `MobileNet-V2_(Pretrained)_best.pth`
*   `ResNet-18_(Pretrained)_best.pth`
*   `best_custom_model.pth`
*   `cam_models/best_model.pth`

### 2. Classification Results
After processing, severity scores are generated. Use the classifier script to classify these scores into categories (healthy, mild, moderate, severe) and generate a final CSV report.
```bash
python classifier.py
```
**Output Details:** `csv/classified_dataset.csv`

### 3. Evaluation Reports & Logs
*   Training logs are saved in the `logs/` directory.
*   Evaluation summaries are found in text files like `from_scratch_evaluation_report.txt` and `pre_trained_evaluation_report.txt`.

### 4. Figures
Visualizations of training progress (loss/accuracy curves) and confusion matrices are generated in `figures/` or `augmented_figures/`.