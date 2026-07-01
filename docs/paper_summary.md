# Paper Summary

## Paper

**Enhanced Skin Disease Classification: Evaluating Deep Learning Models on a Customized Dataset and a Hybrid Model Approach**

Presented at the 2025 7th International Conference on Electrical Information and Communication Technology (EICT), Khulna University of Engineering & Technology, Bangladesh.

## Core Contribution

The study evaluates automated skin disease classification using a customized dataset designed to improve representation of common skin diseases relevant to Bangladesh. The work compares:

- ResNet-18
- MobileNetV2
- MobileNetV2 + XGBoost

## Dataset

The dataset contains 4,190 images across seven classes:

- Athlete's Foot
- Chickenpox
- Melanoma
- Nail Fungus
- Ringworm
- Healthy Skin
- Other Diseases

The paper describes 2,360 locally collected clinical/patient-contributed images and 1,830 public-source images.

## Main Finding

The hybrid MobileNetV2 + XGBoost model achieved the strongest reported performance, with 98% classification accuracy in the study.

## Responsible Release Note

The full dataset is request-only because it contains clinical/patient-contributed medical images and mixed-source data. This repository provides code, documentation, and access instructions without redistributing the full dataset.
