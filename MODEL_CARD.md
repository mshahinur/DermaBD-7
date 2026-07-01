# Model Card: TrustDerm-BD Baselines

## Project

TrustDerm-BD: Bangladesh-Centric Skin Disease Classification Benchmark

## Models

This repository includes baseline implementations for:

1. ResNet-18 feature extractor + fully connected classifier
2. MobileNetV2 transfer learning classifier
3. MobileNetV2 feature extractor + XGBoost classifier

## Best Reported Model

The associated paper reports the hybrid **MobileNetV2 + XGBoost** model as the strongest-performing approach, achieving 98% classification accuracy on the study dataset.

## Intended Use

- Research benchmarking
- Model comparison
- Medical image classification education
- Reproducibility support for the associated paper

## Out-of-Scope Use

- Clinical diagnosis
- Clinical decision support
- Direct deployment in healthcare settings
- Commercial use without further validation and permission

## Evaluation

Recommended reporting:

- Accuracy
- Macro precision, recall, and F1-score
- Weighted precision, recall, and F1-score
- Confusion matrix
- Per-class performance

## Limitations

- Performance depends on the dataset split and preprocessing choices.
- High accuracy does not imply clinical validity.
- The models may be sensitive to lighting, camera quality, skin tone, disease stage, and image source.
- Additional external validation is required before any real-world medical use.

## Future Work

- Grad-CAM or Score-CAM explainability
- Calibration and uncertainty analysis
- Robustness testing under blur, crop, lighting, and compression changes
- Failure-case analysis by class and image source
