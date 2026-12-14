# Model evaluation and deployment results

## Objective

Evaluate the selected terrain segmentation model on the held-out FLAIR-HUB Toy test split and verify that it can run locally on Windows without PyTorch or Torchvision. This provides a segmentation engine for the HAI application and a starting point for the master's thesis.

## Model selection and experimental setup

- Run: `pretrained_finetune_20261213T174208959721Z`.
- Model: IGN FLAIR RGB ResNet34 U-Net, pretrained revision `d8a81bc`.
- Dataset split: 185 training, 32 validation and 33 test images.
- Selected checkpoint: epoch zero, before fine-tuning. The selection record reports an exact match to the pretrained state and the highest validation mIoU (54.9491%). No trained epoch improved on this baseline in the recorded experiment.
- Selection used validation mIoU, not test performance. See [training results](model_training_results.md) for the training configuration and learning curves.
- Evaluation: PyTorch 2.14.1+cu130 on a Tesla T4 in Colab.
- Input: 512 × 512 RGB patches, normalized with the shared model configuration (no division by 255).
- Output: 19 FLAIR channels mapped to CoSIA labels; only 15 active classes (CoSIA IDs 0–14) can be predicted.

## Evaluation method

Pixel accuracy is the number of correctly classified pixels divided by the number of valid reference pixels. Intersection over union (IoU) for each class is the intersection of predicted and reference pixels divided by their union. Mean IoU (mIoU) is the unweighted mean over classes with a nonzero union. Undefined reference pixels (CoSIA ID 18) are excluded. Other inactive reference classes remain in the evaluation, even though the model cannot predict them. Loss is calculated over supervised active-class pixels only.

## Held-out test results

| Metric | Validation (PyTorch) | Test (PyTorch) |
|---|---:|---:|
| Images | 32 | 33 |
| Valid pixels | 8,383,216 | 8,643,880 |
| Loss | 0.840201 | 0.398854 |
| Pixel accuracy (%) | 70.0104 | 86.2820 |
| Mean IoU (%) | 54.9491 | 63.4406 |

The test evaluation processed all 17 batches without skipping any. Of 8,650,752 total pixels, 6,872 were ignored and 8,635,834 were supervised. The recorded evaluation duration was 3.376 seconds; this is not a standalone inference benchmark.

Test accuracy and mIoU are higher than validation by 16.2716 and 8.4915 percentage points, respectively. These are differences between data splits, not gains from fine-tuning. Different class distributions and scene difficulty may contribute to the difference.

### Per-class test IoU

| CoSIA ID | Class | IoU (%) | Prediction status |
|---:|---|---:|---|
| 0 | Building | 82.75 | Active |
| 1 | Greenhouse | 97.22 | Active |
| 2 | Swimming pool | 62.96 | Active |
| 3 | Impervious surface | 72.74 | Active |
| 4 | Pervious surface | 39.11 | Active |
| 5 | Bare soil | 75.42 | Active |
| 6 | Water | 93.76 | Active |
| 7 | Snow | 0.00 | Active |
| 8 | Herbaceous vegetation | 74.07 | Active |
| 9 | Agricultural land | 69.27 | Active |
| 10 | Plowed land | 79.01 | Active |
| 11 | Vineyard | 91.66 | Active |
| 12 | Deciduous | 78.15 | Active |
| 13 | Coniferous | 57.76 | Active |
| 14 | Brushwood | 41.18 | Active |
| 15 | Clear cut | N/A | Inactive |
| 16 | Ligneous | 0.00 | Inactive |
| 17 | Mixed | N/A | Inactive |
| 18 | Undefined | N/A | Ignored reference |

Greenhouse, Water and Vineyard have the highest test IoU. Pervious surface and Brushwood have relatively low IoU among active classes present in the reference masks. Snow has zero IoU because it has no reference pixels but five false-positive predictions. Ligneous has 8,046 reference pixels but cannot be predicted by the selected model, resulting in zero IoU. Clear cut, Mixed and Undefined have no evaluable union and are excluded from the mean. Sixteen class IoUs contribute to the test mIoU.

### Confusion matrix analysis

The matrix uses CoSIA order, with rows representing reference classes and columns representing predicted classes. The five largest off-diagonal counts are:

| Reference | Prediction | Pixels |
|---|---|---:|
| Agricultural land | Plowed land | 121,785 |
| Impervious surface | Pervious surface | 121,378 |
| Herbaceous vegetation | Deciduous | 107,141 |
| Deciduous | Herbaceous vegetation | 80,137 |
| Building | Impervious surface | 73,073 |

These counts identify common errors, but are influenced by class frequency. They do not establish why the model makes each error. The confusion between impervious and pervious surfaces is particularly relevant to terrain classification for maintenance planning. Visual inspection and municipal data are needed to determine practical impact.

The evaluation archive contains the test confusion matrix, per-class IoU plot and five fixed test prediction examples (indices 0, 8, 16, 24 and 32). These examples are qualitative evidence, not a representative sample of all possible scenes.

## ONNX export and validation in Colab

The selected checkpoint was exported to ONNX opset 17, with a fixed float32 input of shape `(1, 3, 512, 512)` and float32 logits of shape `(1, 19, 512, 512)`. The export retains the original FLAIR output order. Shared preprocessing, inactive-channel suppression and CoSIA mapping are performed outside the graph.

| Validation case | Maximum absolute logit difference | Pixel agreement |
|---|---:|---:|
| synthetic | 0.00005341 | 100.00% |
| validation_0 | 0.00001788 | 100.00% |
| validation_15 | 0.00002289 | 100.00% |
| validation_31 | 0.00007391 | 100.00% |

All four cases passed the recorded logit tolerances (absolute and relative 0.001) and minimum pixel agreement of 99.9%. This verifies the export on these cases, not on every possible input. Export validation used ONNX 1.23.2 and ONNX Runtime 1.32.0.

## Windows CPU deployment

The permanent inference module was implemented in `src/hai_projeckt/ml/onnx_inference.py` and validated with `scripts/validation/validate_onnx_inference.py`. The CPU session checks model metadata and SHA-256, validates input and output arrays, and returns a CoSIA mask without importing PyTorch or Torchvision.

All 32 validation images passed on Windows using ONNX Runtime 1.32.0 and CPUExecutionProvider.

| Metric | PyTorch reference | Windows ONNX |
|---|---:|---:|
| Pixel accuracy (%) | 70.01042321 | 70.01044706 |
| Mean IoU (%) | 54.94913243 | 54.94915074 |
| Valid pixels | 8,383,216 | 8,383,216 |

Both absolute metric differences are below the acceptance tolerance of 0.0001 (0.01 percentage points). The mean image inference pipeline time was 0.3129 seconds, including image preprocessing, inference and postprocessing. It excludes application interaction and is from one validation run, not a full application benchmark. Aggregate agreement does not establish exact pixelwise equivalence.

The [Windows validation record](data/windows_inference_validation.json) was manually recorded from successful console output. The original Colab manifest remains unchanged and reports Windows validation as false because it predates the local run.

## Reproducibility and evidence

| Item | Identifier |
|---|---|
| Training commit | `f8bbaad58dc0aee397729194ad7a5f398b7862ec` |
| Evaluation commit | `853410f0e53787dbea654cbd1afa0a1540798e09` |
| Windows inference commit | `f9e9ea2` |
| Windows evidence commit | `ef4bc95` |
| Selected checkpoint SHA-256 | `f0dad0d71b7cebcfc5272a881662262883a78f47b86bfd56d49d879120d4aa91` |
| Original split SHA-256 | `1144cd5e11b6bd7e23ea8e342c0287405a1c76a3b420a2a8bdf8b1e0255d5075` |
| Archived test JSON SHA-256 | `fcbab84cd8daedd97b394e1c782e6778098c5ef58250c24299d6a1a7aafc2aee` |
| ONNX SHA-256 | `ca4bd3a97dff04f13f8d848e8f11dca31a6665167f2b2f0e4f315db853c71a53` |

Original evidence is retained in `pretrained_finetune_20261213T174208959721Z_evaluation_export.zip`, with JSON records and figures under `results/<run-name>/` and the ONNX model and export records under `models/export/<run-name>/`. Large artifacts are kept outside Git tracking. The Windows validator normalizes CRLF line endings in the split JSON before checking the original fingerprint.

## Limitations and thesis implications

- FLAIR-HUB Toy is a public proxy dataset, not the actual Trollhättan municipal dataset. Local terrain types, imagery and annotation rules may differ.
- The held-out split was not used for checkpoint selection in this project. However, overlap with the original pretrained model's training data has not been ruled out; the test results are not evidence of independence from pretraining.
- The fine-tuning experiment used one split, seed and final configuration. No general conclusion that fine-tuning is ineffective can be drawn.
- The model cannot predict four inactive output classes, and the municipal terrain taxonomy may require different classes.
- Fixed-size RGB patch inference is validated; large-image tiling, stitching, georeferencing, GIS integration and human correction remain future work.
- No user study, municipal accuracy assessment or end-to-end application benchmark has been performed.

## Conclusion

The original pretrained checkpoint was selected because it achieved the best recorded validation mIoU. It obtained 86.28199% pixel accuracy and 63.44060% mIoU on the project's held-out test split. ONNX export and local Windows validation succeeded. The model is suitable as a technical starting point for the HAI prototype, while its suitability for municipal maintenance planning must be evaluated using the actual thesis data and user requirements.
