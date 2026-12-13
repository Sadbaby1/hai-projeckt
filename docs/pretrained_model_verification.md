# Pretrained Model Configuration and Semantic Verification

## 1. Purpose

This document records the verification of the pretrained IGN terrain segmentation model and its integration into the HAI project before fine-tuning.

The objectives are to verify:

- Model architecture and input configuration.
- RGB preprocessing and normalization.
- FLAIR and CoSIA class correspondence.
- Original class indexing and loss weighting.
- Dataset and model licensing.
- Reproducibility and methodological limitations.

Verification date: 2026-12-13.

## 2. Official Reference Sources

The following resources are provided by the French National Institute of Geographic and Forest Information (IGN).

| Resource | Source |
|---|---|
| Pretrained model | https://huggingface.co/IGNF/FLAIR-INC_rgb_15cl_resnet34-unet |
| Original implementation | https://github.com/IGNF/FLAIR-1 |
| FLAIR-HUB implementation | https://github.com/IGNF/FLAIR-HUB |
| FLAIR-HUB dataset | https://huggingface.co/datasets/IGNF/FLAIR-HUB |

### 2.1 Reference Repository Revision

The original FLAIR-1 repository was cloned separately from the HAI project for source-code inspection.

Reference Git revision:

`973d0c76c91c1cb92c902a3172dc0ec412eee85d`

Inspected reference files:

- `configs/flair-1-config.yaml`
- `src/flair/data_loader.py`
- `src/flair/tasks_utils.py`

The reference repository is not included in the HAI project.

### 2.2 HAI Project Revision

Integration validation milestone:

`5281860`

Commit message:

`test: validate reproducible terrain segmentation integration`

## 3. Pretrained Model Configuration

| Parameter | Verified configuration |
|---|---|
| Developer | IGN |
| Training dataset | FLAIR-INC |
| Architecture | U-Net |
| Encoder | ResNet34 |
| Framework | Segmentation Models PyTorch |
| Input modality | RGB |
| Input channels | 3 |
| Training patch dimensions | 512 × 512 pixels |
| Output channels | 19 |
| Active classes | 15 |
| Inactive classes | 4 |
| Original spatial resolution | 0.2 meters per pixel |

The shared configuration is implemented in:

`src/hai_projeckt/ml/model_config.py`

The general FLAIR-1 YAML configuration uses a different architecture and five input channels. It must not be interpreted as the exact training configuration of the selected pretrained checkpoint.

## 4. Checkpoint Identification

Model repository:

`IGNF/FLAIR-INC_rgb_15cl_resnet34-unet`

Checkpoint filename:

`FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth`

Configured model revision:

`d8a81bc`

Locally recorded SHA-256 digest:

`d0033871116361360fa6d2024cc4425a01858afdff1bef2ed1d35514cd48a015`

The digest is used to verify checkpoint integrity and ensure consistent model initialization across experiments.

## 5. RGB Preprocessing Verification

The normalization statistics documented in the official model card agree with the shared project configuration.

| Channel | Mean | Standard deviation |
|---|---:|---:|
| Red | 105.08 | 52.17 |
| Green | 110.87 | 45.38 |
| Blue | 101.82 | 44.00 |

Normalization is performed independently for each channel:

`normalized_pixel = (pixel - mean) / standard_deviation`

The original 8-bit pixel intensities are used directly without preliminary division by 255.

Rasterio band indices `(1, 2, 3)` select the RGB channels.

The original IGN implementation performs custom normalization using float64 before conversion to a float32 tensor. The HAI implementation performs normalization directly using float32.

The normalization formula and parameters agree, but exact numerical equivalence with the original implementation has not been established.

Implementation:

`src/hai_projeckt/ml/preprocessing.py`

## 6. Semantic Class Mapping

### 6.1 Original FLAIR Class Indexing

The original FLAIR taxonomy uses label IDs from 1 to 19.

The inspected configuration specifies:

`supervision_starts_at_one: True`

The original dataset loader subtracts one from the reference label values before constructing the class-channel representation.

Consequently, original FLAIR label IDs correspond to zero-based model output indices.

### 6.2 FLAIR-to-CoSIA Correspondence

FLAIR-HUB CoSIA uses class IDs from 0 to 18 with a different class ordering.

The following mapping was verified by comparing the original FLAIR configuration with the official FLAIR-HUB class definitions.

| Terrain class | Original FLAIR ID | Model channel | CoSIA ID | Pretrained status |
|---|---:|---:|---:|---|
| Building | 1 | 0 | 0 | Active |
| Pervious surface | 2 | 1 | 4 | Active |
| Impervious surface | 3 | 2 | 3 | Active |
| Bare soil | 4 | 3 | 5 | Active |
| Water | 5 | 4 | 6 | Active |
| Coniferous | 6 | 5 | 13 | Active |
| Deciduous | 7 | 6 | 12 | Active |
| Brushwood | 8 | 7 | 14 | Active |
| Vineyard | 9 | 8 | 11 | Active |
| Herbaceous vegetation | 10 | 9 | 8 | Active |
| Agricultural land | 11 | 10 | 9 | Active |
| Plowed land | 12 | 11 | 10 | Active |
| Swimming pool | 13 | 12 | 2 | Active |
| Snow | 14 | 13 | 7 | Active |
| Clear cut | 15 | 14 | 15 | Inactive |
| Mixed | 16 | 15 | 17 | Inactive |
| Ligneous | 17 | 16 | 16 | Inactive |
| Greenhouse | 18 | 17 | 1 | Active |
| Other / Undefined | 19 | 18 | 18 | Inactive |

All 19 class correspondences agree with the implemented mapping.

The CoSIA visualization colors also agree with the official FLAIR-HUB class definitions.

Implementation:

- `src/hai_projeckt/ml/class_mapping.py`
- `src/hai_projeckt/ml/terrain_classes.py`

The Other-to-Undefined correspondence is a practical mapping between taxonomies and does not establish identical annotation definitions.

## 7. Active and Inactive Classes

The original model was trained using 15 active categories while retaining 19 output channels.

Inactive FLAIR output indices:

`(14, 15, 16, 18)`

Corresponding inactive CoSIA class IDs:

`(15, 16, 17, 18)`

The original implementation constructs a weighted cross-entropy loss from the configured class weights.

The recorded checkpoint criterion weights agree with the documented configuration:

`[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0]`

Zero-weight classes are excluded from direct target-class supervision. However, zero-weight targets do not automatically suppress their corresponding output logits.

The HAI pretrained inference pipeline explicitly suppresses inactive output channels before calculating the predicted class.

Undefined CoSIA reference pixels are excluded from evaluation using ignore index 18.

The class supervision policy for subsequent fine-tuning must be defined separately.

## 8. Reproducibility Evidence

The integrated inference pipeline was evaluated using the FLAIR-HUB Toy validation split.

| Metric | Result |
|---|---:|
| Validation images | 32 |
| Total pixels | 8,388,608 |
| Valid pixels | 8,383,216 |
| Ignored pixels | 5,392 |
| Pixel accuracy | 70.0104% |
| Mean IoU | 54.9491% |
| Confusion matrix entries | 361 |
| Different confusion matrix entries | 0 |

Fresh-runtime execution reproduced the original pretrained baseline confusion matrix and evaluation metrics.

Supporting artifacts:

- `notebooks/02_pretrained_model.ipynb`
- `notebooks/03_model_integration_validation.ipynb`
- `docs/data/pretrained_validation_evaluation.json`
- `docs/figures/pretrained_confusion_matrix.png`

These results establish regression consistency between the original project baseline and the reusable inference implementation.

## 9. Licensing and Attribution

| Resource | Declared license |
|---|---|
| IGN pretrained model | Etalab Open Licence 2.0 |
| FLAIR-HUB dataset | Etalab Open Licence 2.0 |
| FLAIR-HUB source code | Apache 2.0 |

The model and dataset originate from IGN.

Redistribution and derivative work must comply with the applicable license conditions, including attribution requirements.

Dataset and model references should be retained in project documentation and subsequent research publications.

## 10. Scientific and Technical Limitations

- Potential overlap between the pretrained model's training data and the FLAIR-HUB Toy evaluation dataset remains unresolved.
- FLAIR-HUB incorporates earlier FLAIR datasets. Therefore, independent generalization cannot be assumed from the current evaluation.
- Corresponding class names do not establish identical annotation definitions across datasets.
- Exact numerical equivalence with the original IGN preprocessing and software environment has not been established.
- Identical aggregate confusion matrices do not establish pixel-level prediction equivalence across every validation image.
- The model was developed for French aerial imagery. Generalization to Swedish municipal drone imagery remains untested.
- Differences in spatial resolution, sensor characteristics, seasonal conditions and geographic environments may affect segmentation performance.
- Fine-tuning hyperparameters and inactive-class supervision policies require separate experimental justification.

## 11. Conclusion

The pretrained model configuration, RGB normalization parameters, class ordering, class correspondence and inactive-class configuration agree with the inspected IGN documentation and source code.

No changes to the existing shared model configuration or class mapping are required based on this verification.

The reusable pretrained inference pipeline provides a reproducible reference for subsequent transfer learning experiments.

Future fine-tuning experiments must explicitly define their target class ordering, supervision policy and evaluation protocol while preserving comparability with the pretrained baseline.