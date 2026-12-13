# Data Exploration and Preparation

## 1. Introduction

This document presents the dataset exploration, preparation, statistical analysis and validation conducted for the Human–AI Interaction (HAI) terrain segmentation project.

The objective is to establish a reliable data foundation for an AI-assisted application that automatically segments aerial imagery and enables users to inspect and correct segmentation results.

The project also serves as preparatory work for a master's thesis in AI-based terrain segmentation for municipal maintenance planning.

## 2. Dataset Selection

The FLAIR-HUB Toy dataset was selected as a publicly available development dataset while awaiting access to the municipality-specific dataset.

The initial data-processing components were developed during master's thesis preparation and subsequently migrated, adapted, extended and validated within the HAI project.

### 2.1 Dataset Characteristics

| Property | Value |
|---|---|
| Dataset | FLAIR-HUB Toy |
| Image–mask pairs | 250 |
| Image dimensions | 512 × 512 pixels |
| Spectral channels | 4 |
| Channel composition | Red, Green, Blue, Near-infrared |
| Image format | GeoTIFF |
| Spatial resolution | 0.2 m/pixel |
| Defined terrain classes | 19 |
| Observed classes | 18 |
| Total annotated pixels | 65,536,000 |
| Geographical groups | 160 |

The dataset provides pixel-level semantic annotations suitable for supervised semantic segmentation.

## 3. Dataset Inspection and Pairing

The dataset was inspected programmatically using Python, NumPy and Rasterio.

The inspection examined image dimensions, spectral channels, data types, spatial resolution and segmentation mask characteristics.

An automated pairing mechanism was implemented to associate each aerial image with its corresponding segmentation mask.

The pairing procedure identified:

- 250 matched image–mask pairs.
- Zero missing segmentation masks.

This automated procedure eliminates the need for manual file matching and supports reproducible data loading.

## 4. Dataset Integrity Validation

A dedicated validation script was implemented to assess dataset consistency before model training.

The validation included:

- Image and mask dimensions.
- Coordinate reference system consistency.
- Spatial transformation consistency.
- Valid segmentation class identifiers.
- Image and mask availability.

### 4.1 Validation Results

| Validation outcome | Count |
|---|---:|
| Valid image–mask pairs | 250 |
| Invalid pairs | 0 |
| Missing masks | 0 |
| Successfully validated pairs | 100% |

These results confirm that all discovered image–mask pairs passed the implemented structural and spatial consistency checks.

## 5. Exploratory Data Analysis

### 5.1 Pixel-Level Class Distribution

The number and proportion of pixels belonging to each terrain class were calculated across the complete dataset.

![Pixel-level class distribution](figures/class_pixel_distribution.png)

The five most represented terrain classes were:

| Terrain class | Pixel proportion |
|---|---:|
| Herbaceous vegetation | 19.39% |
| Deciduous | 18.47% |
| Agricultural land | 12.57% |
| Impervious surface | 9.58% |
| Coniferous | 6.73% |

Herbaceous vegetation, deciduous vegetation and agricultural land collectively represent approximately 50.43% of all annotated pixels.

The distribution demonstrates substantial class imbalance, which may influence model learning and segmentation performance.

### 5.2 Image-Level Class Distribution

The number of images containing each terrain class was also calculated.

![Image-level class distribution](figures/class_image_distribution.png)

Herbaceous vegetation appears in 193 images, deciduous vegetation in 176 images and brushwood in 128 images.

Conversely, several terrain classes have limited representation.

| Terrain class | Images containing class |
|---|---:|
| Clear cut | 0 |
| Mixed | 1 |
| Ligneous | 3 |
| Snow | 9 |
| Greenhouse | 11 |

These findings indicate that pixel frequency and image frequency should both be considered when evaluating dataset representativeness.

The complete numerical results are available in [class_distribution.json](data/class_distribution.json).

## 6. Geographical Dataset Partitioning

A geographical group-based splitting strategy was implemented using Scikit-learn's GroupShuffleSplit.

Images were grouped according to their region and geographical tile identifiers. Images belonging to the same group were assigned exclusively to one dataset subset.

A fixed random seed of 42 was used to support reproducibility.

The target group-level partitioning ratio was 70% training, 15% validation and 15% testing.

### 6.1 Dataset Split Results

![Dataset split distribution](figures/split_size_distribution.png)

| Subset | Images | Image proportion | Geographical groups |
|---|---:|---:|---:|
| Training | 185 | 74.0% | 112 |
| Validation | 32 | 12.8% | 24 |
| Testing | 33 | 13.2% | 24 |
| Total | 250 | 100% | 160 |

The resulting image proportions differ from the target group proportions because geographical groups contain different numbers of images.

The dataset assignments are preserved in `training/splits.json`.

### 6.2 Geographical Separation Validation

An independent validation script was implemented to verify the saved dataset assignments without regenerating them.

| Validation criterion | Result |
|---|---:|
| Total available pairs | 250 |
| Total assigned pairs | 250 |
| Missing pairs | 0 |
| Unexpected pairs | 0 |
| Training–validation group overlap | 0 |
| Training–testing group overlap | 0 |
| Validation–testing group overlap | 0 |
| Validation errors | 0 |

All implemented validation checks passed successfully.

The results establish geographical group-level separation between the three subsets.

The complete validation evidence is available in [split_validation.json](data/split_validation.json).

### 6.3 Class Distribution Across Subsets

![Class distribution across dataset subsets](figures/split_class_distribution.png)

The class distributions vary between the training, validation and testing subsets.

The following classes are absent from individual subsets:

| Subset | Missing classes |
|---|---|
| Training | Clear cut |
| Validation | Clear cut, Ligneous, Mixed |
| Testing | Snow, Clear cut, Mixed |

No terrain class observed in the validation or testing subsets is completely absent from the training subset.

However, differences in class representation may influence evaluation results and should be considered when comparing segmentation performance across subsets.

Detailed statistics are available in [split_distribution.json](data/split_distribution.json).

## 7. Implications for Machine Learning

The exploratory analysis