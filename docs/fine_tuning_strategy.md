# Fine-tuning strategy for pretrained terrain segmentation

## Objective and setup

Select a stable initial fine-tuning policy for the HAI terrain segmentation project, as preparation for the master's thesis. Experiments used the IGN FLAIR RGB ResNet34 U-Net checkpoint (revision `d8a81bc`), the FLAIR-HUB Toy dataset (185 training and 32 validation images), Adam, batch size 2, seed 42, no augmentation and all parameters trainable. The model retains 19 FLAIR output channels; loss and predictions use the 15 active classes, and evaluation uses CoSIA labels with Undefined (18) ignored. The test split was not used for these diagnostic experiments.

## Reported diagnostic results

Each training experiment started from the original pretrained weights and ran for one epoch unless stated otherwise. Values below are from the Colab outputs recorded during development; they are not independent repeated trials.

| Experiment | Learning rate | BN running statistics | Validation loss | Accuracy (%) | mIoU (%) |
|---|---:|---|---:|---:|---:|
| Pretrained baseline (no training) | — | Original | 0.840201 | 70.0104 | 54.9491 |
| Initial fine-tuning | 1e-4 | Updated | 3.984432 | 43.3931 | 22.6491 |
| Reduced LR | 1e-5 | Updated | 1.389444 | 60.6376 | 42.3647 |
| Reduced LR | 1e-6 | Updated | 1.137421 | 64.3202 | 44.5426 |
| Zero LR diagnostic | 0 | Updated | 1.145899 | 65.5316 | 45.8107 |
| Frozen BN | 1e-5 | Frozen | 0.859806 | 69.4418 | 54.2746 |
| Frozen BN | 1e-6 | Frozen | 0.850508 | 70.2651 | 54.9189 |

A separate one-batch smoke test produced 54.4510% validation mIoU after one optimizer update at 1e-4. Restoring the original 138 BN buffers in the initial one-epoch checkpoint reduced validation mIoU to 7.2097% (accuracy 24.6133%, loss 38.601172). This post-hoc intervention does not isolate the effect of BN during training, because weights and statistics may have adapted together.

The zero-LR experiment verified that every parameter remained unchanged, yet mIoU decreased by 9.1384 percentage points relative to the baseline. This supports the role of changing running statistics (or other mutable model state). Freezing BN statistics at 1e-5 improved mIoU by 11.9099 points over the corresponding normal-BN experiment. At 1e-6, freezing BN gave the closest one-epoch mIoU to the original baseline (0.0302 points lower). All 46 BN layers had unchanged running statistics in the frozen-BN diagnostics.

## Approved initial configuration

- Adam, learning rate 1e-6; all model parameters trainable, including BN affine weights and biases.
- Freeze BN running statistics by setting BN layers to evaluation mode after each training-mode switch.
- Batch size 2, maximum 30 training epochs, seed 42, no augmentation.
- Monitor validation mIoU; early stopping patience 10, minimum improvement 0.0001 (absolute mIoU fraction).
- Evaluate the untouched model at epoch zero. Save it as the initial best and last checkpoint, and initialize early stopping from its score. Epoch zero has null training metrics. Replace the best checkpoint only on a strict mIoU improvement; last checkpoint tracks the latest completed epoch.

## Implementation validation

The updated training pipeline passed the following development checks, as reported by the local and Colab validation outputs. These checks are distinct from the real-data diagnostic experiments above.

| Validation check | Result |
|---|---|
| Local Python syntax validation | Passed |
| Synthetic CPU checks for frozen BN statistics, parameter updates and early stopping | Passed (return code 0) |
| Epoch-zero checkpoint retained when validation mIoU decreased from 0.55 to 0.54 | Passed |
| Epoch-one checkpoint selected when validation mIoU increased from 0.55 to 0.56 | Passed |
| Last checkpoint tracks the latest completed epoch | Passed |
| Epoch-zero training metrics and optimizer state | Passed |
| Training history serialization and checkpoint configuration metadata | Passed |
| Real pretrained GPU integration with the final configuration | Pending |

The epoch-zero tests used a small synthetic model, four synthetic images, real training and checkpoint functions, and simulated validation scores. Both scenarios completed successfully (return code 0). The early stopping counter increased to 1/10 without improvement and remained at 0/10 with improvement. The tests verified checkpoint selection, not actual segmentation quality or generalization.

The final GPU integration test could not be completed because the current Colab runtime reported PyTorch `2.14.1+cpu` and CUDA unavailable. The reason for GPU unavailability was not confirmed. The updated implementation is committed following successful CPU validation, with real pretrained GPU integration explicitly pending.

## Limitations and next steps

The results are single-epoch diagnostics on one validation split, not proof of optimal hyperparameters or improved generalization. GPU determinism is not guaranteed. The validation split was used for configuration selection, so final performance must be evaluated on the held-out test split after model selection. Possible overlap between the public pretrained model's training data and the Toy dataset remains unverified. Municipal imagery may differ from the public dataset. The next step is to prepare the model training notebook (`04_model_training.ipynb`). When GPU access is available, run a real pretrained integration test with the final configuration before starting the multi-epoch experiment. After model selection, perform held-out evaluation and compare the selected checkpoint with the original pretrained baseline.
