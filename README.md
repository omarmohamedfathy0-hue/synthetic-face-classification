# Real and synthetic face images

This experiment uses labeled face crops to study visual cues that separate real and generated images. A ResNet-50 backbone feeds a classifier with batch normalization and two dropout layers.

[Open the notebook](experiment.ipynb) · [Get the dataset on Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)

## Current evaluation · December 31, 2026

The original checkpoint and deployed inference export are available. A verified labeled held-out face corpus was unavailable for this evaluation, so no new face-classification accuracy is reported. **The 99.90% figure is historical validation accuracy, not a held-out test score.**

The next evaluation needs documented train, validation and test provenance for face crops from the intended dataset. General CIFAKE images cannot validate the face domain. Full original training remains incomplete.

## Experiment record

The original log shows 99.90% validation accuracy at epoch 7. Logging stops during epoch 8, with no held-out test score.

The saved run used 100,000 training images and 20,000 validation images. The plot includes only complete epochs. The revised notebook adds held-out testing and saves the best state directly.

![Training and validation accuracy by epoch](reports/accuracy.svg)

[Inspect the logged loss and accuracy values](reports/history.csv)

## How it works

| Stage | Design |
| --- | --- |
| Partition | Use the supplied train, valid and test directories. Check that their class names match before training. Evaluate the test split once after selecting the best validation checkpoint. |
| Images | Resize to 256 × 256. Apply random resized crops and flips during training, and use a 224 × 224 center crop for validation and testing. |
| Network | ResNet-50 with ImageNet V2 weights and a 512 → 128 → 2 classifier |
| Optimization | AdamW at 0.0001 and weight decay 0.01. Multiply the learning rate by 0.1 every three epochs. |
| Run | 10 epochs with a batch size of 64 and seed 42 |

## Run locally

Use Python 3.11 or 3.12 in a fresh virtual environment. From the repository root, install the dependencies and open the notebook.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab experiment.ipynb
```

Download the linked dataset under its source terms and extract it into `data/`. Set `DATA_DIR` to the folder directly above the following entries. Each class folder must contain image files.

```text
data/real_vs_fake/real-vs-fake/
    train/{fake,real}/
    valid/{fake,real}/
    test/{fake,real}/
```

Run the cells in order. On Kaggle, import the notebook and attach the linked dataset. The notebook checks both common Kaggle mount paths. For a short first run, set `EPOCHS = 1` and use a small copy of the dataset with every class represented. A GPU is recommended for the full run. The first run downloads ImageNet weights unless PRETRAINED is set to False. Random initialization changes the experiment.

## Try the trained model

The [DeepSight demo](demo/README.md) accepts a single face crop in an Arabic–English Gradio interface or from the command line. It reads the notebook’s saved label order and uses the validation transform. After training, run the following from the repository root.

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

The demo guide also covers the original V2 training checkpoint, local JSON output, offline tests and the optional CPU container.

## Offline checks

Run `python smoke_test.py` with the notebook dependencies installed. The check creates two examples per class in each split and runs one CPU epoch with random initialization. It compares the restored notebook and demo predictions and verifies the exported confusion matrix. Run `python -m unittest discover -s demo -v` for six additional checks covering input handling, preprocessing, network shape and checkpoint metadata. Neither command downloads images or weights.

## Results from a new run

The notebook writes to `artifacts/synthetic-face-classification/`. Change `OUT` before each run to keep earlier artifacts.

| File | Contents |
| --- | --- |
| `best.pt` | Model state, label order and selected epoch |
| `history.json` | Training and validation losses and accuracy fractions by epoch |
| `metrics.json` | Selected epoch, validation accuracy and held-out test results |
| `confusion.csv` | Counts by actual class in rows and predicted class in columns |

## Limits and next experiment

The two classes may differ in preprocessing or compression. Evaluate unseen image sources before drawing conclusions about generalization. The output cannot establish identity or prove whether a particular photograph is authentic.

The repository contains code and documentation. Dataset files and trained weights are not distributed in this repository.

**Omar Mohamed Fathy** · [Portfolio](https://omar-m-fathy-portfolio.vercel.app/)
