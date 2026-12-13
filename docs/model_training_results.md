# Model training results

## Objective

Evaluate whether fine-tuning the pretrained IGN FLAIR RGB ResNet34 U-Net improves terrain segmentation on the FLAIR-HUB Toy validation split. This experiment supports the HAI project and prepares a reusable training workflow for the master’s thesis.

## Experimental setup

- Run: `pretrained_finetune_20261213T174208959721Z`.
- Repository revision: `f8bbaad58dc0aee397729194ad7a5f398b7862ec`.
- Dataset: 185 training images, 32 validation images and 33 held-out test images. No test metrics were calculated.
- Adam, learning rate `1e-6`, batch size 2, seed 42, no augmentation, all parameters trainable with BN running statistics frozen.
- Maximum 30 epochs; early stopping patience 10 and minimum improvement 0.0001; validation mIoU used for checkpoint selection, including epoch zero.
- Model outputs retain 19 FLAIR channels; 15 active classes are used for supervision and prediction; Undefined (CoSIA ID 18) is ignored in evaluation.
- Runtime: Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130, segmentation-models-pytorch 0.6.0.
- Split SHA-256: `1144cd5e11b6bd7e23ea8e342c0287405a1c76a3b420a2a8bdf8b1e0255d5075`.

## Results

Training completed 10 epochs, consistent with early stopping after ten epochs without improvement. The sum of recorded epoch durations, including epoch-zero evaluation, was 173.68 seconds (not total wall-clock runtime). The highest validation mIoU was 54.9491% at epoch zero. The best trained epoch was epoch 1 (54.9193%). No trained epoch exceeded the baseline.

| Epoch | Train loss | Train accuracy (%) | Train mIoU (%) | Val loss | Val accuracy (%) | Val mIoU (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | — | — | 0.8402 | 70.0104 | 54.9491 |
| 1 | 0.4959 | 81.6921 | 59.7285 | 0.8505 | 70.2657 | 54.9193 |
| 2 | 0.4470 | 83.6479 | 61.6970 | 0.8430 | 70.0067 | 54.6418 |
| 3 | 0.4215 | 84.3683 | 62.8030 | 0.8851 | 68.4359 | 52.4789 |
| 4 | 0.4015 | 84.9454 | 63.4170 | 0.8772 | 69.8327 | 53.7524 |
| 5 | 0.3820 | 85.8912 | 64.6022 | 0.8889 | 69.4329 | 53.3830 |
| 6 | 0.3690 | 86.4315 | 65.3568 | 0.8756 | 69.9535 | 53.4917 |
| 7 | 0.3557 | 87.1984 | 66.6013 | 0.9092 | 69.8303 | 53.6275 |
| 8 | 0.3469 | 87.4188 | 66.6587 | 0.8978 | 70.1396 | 54.2355 |
| 9 | 0.3351 | 87.9639 | 67.5324 | 0.9009 | 70.2963 | 54.4036 |
| 10 | 0.3289 | 88.1849 | 67.8199 | 0.9066 | 69.8652 | 53.7370 |

## Per-class validation IoU

| Class | Epoch 0 (%) | Epoch 10 (%) | Change (percentage points) |
|---|---:|---:|---:|
| Building | 80.9773 | 80.7107 | -0.2666 |
| Greenhouse | 99.3742 | 96.7873 | -2.5869 |
| Swimming pool | 43.5650 | 37.7532 | -5.8117 |
| Impervious surface | 69.4862 | 67.7429 | -1.7432 |
| Pervious surface | 32.5890 | 28.1802 | -4.4088 |
| Bare soil | 18.2698 | 19.3624 | +1.0926 |
| Water | 61.9977 | 58.4741 | -3.5236 |
| Snow | 18.9699 | 26.5557 | +7.5858 |
| Herbaceous vegetation | 51.8801 | 53.1748 | +1.2947 |
| Agricultural land | 78.2656 | 81.4258 | +3.1602 |
| Plowed land | 32.5502 | 35.5969 | +3.0467 |
| Vineyard | 89.1791 | 89.1918 | +0.0127 |
| Deciduous | 61.7653 | 58.4500 | -3.3153 |
| Coniferous | 60.8429 | 51.4668 | -9.3761 |
| Brushwood | 24.5248 | 21.1823 | -3.3425 |

Clear cut, Ligneous, Mixed and Undefined have null IoU in both records.

## Interpretation and model selection

Training loss fell from 0.4959 to 0.3289, while training mIoU rose from 59.73% to 67.82%. Validation mIoU ended -1.2121 percentage points relative to the pretrained baseline. This pattern is consistent with overfitting, but does not establish its cause. Class-level changes were mixed.

- `best_model.pt`: epoch 0, selected using validation mIoU; retains the pretrained model.
- `last_model.pt`: epoch 10, retained as the experimental fine-tuned model.
- The selected checkpoint achieved zero improvement over the original baseline. The experiment demonstrates a functional training and model-selection workflow, not improved generalization.

## Implementation validation

The run manifest reports successful GPU integration. The executed notebook records passing history and checkpoint checks for the smoke test and full run. Each training epoch records 93 processed batches and each validation evaluation records 16, with no skipped batches. The notebook checks frozen BN buffers and model updates during the smoke test; the subprocess output itself is not retained in the uploaded notebook. The checkpoint binaries were not independently inspected for this report.

## Reproducibility and artifacts

Source records: `training_history.json`, `training_summary.json`, `run_manifest.json` and the executed `04_model_training.ipynb`. Preserve these JSON records and learning curves with the experiment documentation. Keep large checkpoints and the original artifact ZIP outside Git.

## Limitations and next steps

This is one configuration, seed and validation split. Possible overlap between the pretrained model’s training data and the Toy dataset is unverified. Results may not transfer to municipal aerial imagery. No held-out test performance has been measured. Evaluate the selected checkpoint in notebook 05, verify equivalence with the original pretrained model, and validate deployment export. Any further fine-tuning strategy should be chosen using validation data rather than the held-out test set.
