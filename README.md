# TrustDerm-BD

### Bangladesh-Centric Skin Disease Classification Benchmark

Official research artifact for the paper:

**Enhanced Skin Disease Classification: Evaluating Deep Learning Models on a Customized Dataset and a Hybrid Model Approach**

TrustDerm-BD documents a custom skin disease classification benchmark built around a 4,190-image dataset covering seven skin condition categories. The project includes reproducible baseline pipelines for ResNet-18, MobileNetV2, and a hybrid MobileNetV2 + XGBoost classifier.

> **Medical disclaimer:** This repository is for academic research only. It is not a medical device and must not be used for clinical diagnosis, triage, or treatment decisions.

## Dataset Summary

The TrustDerm-BD dataset contains 4,190 images across seven classes:

- Athlete's Foot
- Chickenpox
- Melanoma
- Nail Fungus
- Ringworm
- Healthy Skin
- Other Diseases

Data sources described in the paper:

- 2,360 locally collected clinical/patient-contributed images
- 1,830 public-source images

The full dataset is **not publicly included** in this repository because it contains clinical/patient-contributed medical images and mixed-source data. See [DATA_ACCESS.md](DATA_ACCESS.md) for the request process.

## Models

This repository provides reproducible implementations for:

- ResNet-18 feature extractor + fully connected classifier
- MobileNetV2 transfer learning classifier
- MobileNetV2 feature extractor + XGBoost classifier

The paper reports that the hybrid MobileNetV2 + XGBoost approach achieved the strongest overall performance, with 98% classification accuracy on the study dataset.

## Repository Structure

```text
trustderm-bd/
├── README.md
├── LICENSE
├── DATA_ACCESS.md
├── DATASET_CARD.md
├── MODEL_CARD.md
├── CITATION.cff
├── requirements.txt
├── src/
│   ├── common.py
│   ├── train_resnet18_feature_classifier.py
│   ├── train_mobilenetv2.py
│   ├── train_hybrid_mobilenet_xgboost.py
│   └── evaluate_predictions.py
├── notebooks/
│   └── README.md
├── results/
│   └── README.md
├── docs/
│   └── paper_summary.md
└── sample_data/
    └── README.md
```

## Expected Dataset Layout

After receiving dataset access, place the dataset outside the repository and pass paths to the scripts:

```text
dataset/
├── Training/
│   ├── Athletes Foot/
│   ├── Chickenpox/
│   ├── Healthy Skin/
│   ├── Melanoma/
│   ├── Nail Fungus/
│   ├── Other Diseases/
│   └── Ringworm/
└── Testing/
    ├── Athletes Foot/
    ├── Chickenpox/
    ├── Healthy Skin/
    ├── Melanoma/
    ├── Nail Fungus/
    ├── Other Diseases/
    └── Ringworm/
```

Do not commit the dataset to GitHub.

## Installation

```bash
git clone https://github.com/<your-username>/trustderm-bd.git
cd trustderm-bd
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### ResNet-18 Feature Classifier

```bash
python src/train_resnet18_feature_classifier.py \
  --train-dir /path/to/dataset/Training \
  --test-dir /path/to/dataset/Testing \
  --output-dir outputs/resnet18
```

### MobileNetV2 Transfer Learning

```bash
python src/train_mobilenetv2.py \
  --train-dir /path/to/dataset/Training \
  --test-dir /path/to/dataset/Testing \
  --output-dir outputs/mobilenetv2
```

### Hybrid MobileNetV2 + XGBoost

```bash
python src/train_hybrid_mobilenet_xgboost.py \
  --train-dir /path/to/dataset/Training \
  --test-dir /path/to/dataset/Testing \
  --output-dir outputs/hybrid_mobilenet_xgboost
```

## Dataset Access

The full TrustDerm-BD dataset is not publicly downloadable. Researchers may request access for non-commercial academic use by contacting:

**shahinur.rahman.ch@gmail.com**

Access is subject to research purpose, institutional affiliation, ethics status, contributor permissions, and agreement to a data-use policy. See [DATA_ACCESS.md](DATA_ACCESS.md).

## Project Page

A polished one-page project site is available at [docs/index.html](docs/index.html). After pushing to GitHub, enable GitHub Pages from the `docs/` folder to publish it as a public project page.

## License

The code in this repository is released under the MIT License.

The dataset/images are **not** covered by the MIT License and are not publicly redistributed through this repository.

## Citation

If you use this repository, cite the paper and this project. See [CITATION.cff](CITATION.cff).
