# Dataset Card: TrustDerm-BD

## Dataset Name

TrustDerm-BD

## Description

TrustDerm-BD is a Bangladesh-centric skin disease image dataset developed for automated skin disease classification research. The dataset was used in the study **Enhanced Skin Disease Classification: Evaluating Deep Learning Models on a Customized Dataset and a Hybrid Model Approach**.

## Dataset Size

- Total images: 4,190
- Locally collected clinical/patient-contributed images: 2,360
- Public-source images: 1,830

## Classes

- Athlete's Foot
- Chickenpox
- Melanoma
- Nail Fungus
- Ringworm
- Healthy Skin
- Other Diseases

## Intended Use

- Academic research
- Medical image classification benchmarking
- Transfer learning and hybrid model evaluation
- Responsible AI and explainability research

## Out-of-Scope Use

- Clinical diagnosis
- Treatment decisions
- Patient triage
- Commercial deployment
- Any use that attempts to identify individuals

## Access

The full dataset is not publicly released. Access may be requested for non-commercial academic research subject to ethical review, contributor permissions, and a data-use agreement. See [DATA_ACCESS.md](DATA_ACCESS.md).

## Known Limitations

- The dataset may contain class imbalance.
- Image quality may vary by lighting, camera/device, distance, and disease stage.
- Public-source and local clinical images may have different distributions.
- Model performance may not generalize to all populations or clinical environments.
- Labels should be treated as research labels, not clinical diagnostic authority.

## Ethical Considerations

Medical image datasets require careful governance. This dataset includes clinical/patient-contributed images, so public redistribution is restricted until permission and license status are fully audited.
