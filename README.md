# TAB-Mamba

A simple PyTorch project for multimodal survival prediction. The model combines medical record text features, gene features, and clinical features, then uses Bi-Mamba / Mamba-based sequence modeling and C-index evaluation.

## Project Structure

```text
TAB-Mamba/
|-- train.py                  # Training entry point
|-- bi_mamba/                 # Bidirectional Mamba wrapper
|-- data/                     # Data loading, splitting, and segment counting
|-- model/                    # Fusion, attention, and feature padding modules
`-- survival/                 # Survival model and loss functions
```

## Requirements

Main dependencies:

```text
python
torch
numpy
pandas
scikit-learn
lifelines
mamba-ssm
openpyxl
```

`data/DataLoad.py` also imports `bert.BertTextEncoder`, so the local `bert` module and Chinese BERT weights must be available before running training.

## Data

The training data is read from an Excel file passed at runtime. The Excel file should contain patient IDs, medical record text columns, diagnosis time, death time, survival status, clinical features, and gene features.

BERT text features are cached under `cached_features/`.

## Run

```bash
python train.py --data-file your_data.xlsx
```

The script will:

1. Split 20% of the data as a fixed test set.
2. Run 5-fold cross-validation on the remaining data.
3. Evaluate with C-index.
4. Save the best model on the fixed test set.

## Split Data

```bash
python data/split_data.py --input-file your_data.xlsx --train-output train.xlsx --test-output test.xlsx --label-column label
```

## Output

Best model:

```text
best_survival_model_fold_*.pth
```

Cached text features:

```text
cached_features/
```
## Contributors

- **Xiaolu Xu** – Methodology, original draft, model development
- **Jingyi Zhou** – Data processing, experiment implementation