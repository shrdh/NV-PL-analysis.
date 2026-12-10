# Sensor A: ReLU MLP Evaluation

Code accompanying *15 mK-Level Accuracy in All-Optical NV Diamond Thermometry via Interpretable Deep Learning*.

This package evaluates a ReLU MLP and optionally generates mode figures. 

The package contains:

- `README.md`
- `mlp_relu_sensor_A.py`
- `requirements.txt`

Experimental data and saved model weights are not included.

## Model architecture

The model accepts 1,340 spectral features and predicts temperature directly in Kelvin.

| Layer | Number of units | Activation |
| --- | ---: | --- |
| Input | 1340 | — |
| Hidden Dense 1 | 1340 | ReLU |
| Hidden Dense 2 | 1000 | ReLU |
| Hidden Dense 3 | 500 | ReLU |
| Hidden Dense 4 | 250 | ReLU |
| Hidden Dense 5 | 150 | ReLU |
| Hidden Dense 6 | 75 | ReLU |
| Hidden Dense 7 | 64 | ReLU |
| Output Dense | 1 | Linear |

All Dense layers include biases.

- Hidden layers: 7
- Total Dense layers, including the output: 8
- Network parameters: 3,817,594, excluding optimizer-state variables
- Input shape: `(samples, 1340)`
- Output shape: `(samples, 1)`

The final 64-unit hidden layer supplies the activations used for mode visualization.

The script loads an existing trained model; it does not retrain the network.

## Prediction workflow

For each wavelength, the mean and population standard deviation are calculated from the training spectra. These same statistics are used to z-score-normalize both training and testing spectra.

The training/test split is 80%/20%, with shuffling enabled and split seed 42.

Temperature labels are converted from Celsius to Kelvin. No target normalization or inverse transformation is used.

Training and testing RMSE are calculated from actual predictions in Kelvin. Manuscript values are not substituted for calculated results.

## Inputs and data selection

Provide the original prepared CSV:

- First column: temperature in Celsius.
- Remaining columns: spectral values with wavelength headers in nm.

Upstream preparation of the demeaned spectral matrix is not implemented here.

Dataset-specific row selection and observation exclusion remain in the Python configuration. Inspect these settings before using a different dataset. If the input is already restricted to the analysis subset, adapt the selection settings accordingly.

Saved-model evaluation requires the same observations, feature order, training split and preprocessing used for the original model.

## Installation and execution

Use Python 3.9 and the versions listed in `requirements.txt`, based on the supplied analysis environment. Identical numerical results across different hardware are not guaranteed.

```bash
python -m pip install -r requirements.txt
python mlp_relu_sensor_A.py --data sensor_A_spectra.csv --model saved_model.keras
```

Replace the example paths with the actual external files.

To inspect available options:

```bash
python mlp_relu_sensor_A.py --help
```

Use a separate output directory for each run to preserve previous results.

## Mode figures

The final hidden layer produces 64 activations per training spectrum. These activations are cross-multiplied with centered, standardized training spectra to construct 64 xMoDs.

The training spectra are already mean-centered through z-score normalization. Explicit centering therefore agrees with the original training-z-score calculation up to numerical precision.

PCA is applied to the collection of 64 xMoDs, retaining six components. The first three directions are plotted, with the second direction sign-reversed for display.

Axes are labelled:

- Wavelength (nm)
- Significance (au)

Here, “au” denotes arbitrary units, not statistical significance. PCA signs are arbitrary, and numerical details can vary with the fitted model, preprocessing and software environment.

To generate mode figures:

```bash
python mlp_relu_sensor_A.py --data sensor_A_spectra.csv --model saved_model.keras --make-modes
```

This loads the saved network and does not retrain it.

## Outputs and reuse

Outputs include calculated errors, predictions, preprocessing artifacts, model configuration and, when requested, mode arrays and PNG/PDF figures.

Generated outputs may contain experimental information and are not included in this code-only distribution.

## Adapting the analysis to Sensors B and C

For Sensors B and C, use the corresponding sensor's:

- Prepared dataset and wavelength order.
- Verified observation selection.
- Trained model.
- Training-derived preprocessing statistics.
- Appropriate input dimensions and architecture checks.

Use a distinct output directory for each sensor. Changing the filename alone does not reproduce another sensor's analysis.



## Download the trained Sensor A model

Download [sensor_A_mlp_relu.keras](https://github.com/shrdh/NV-PL-analysis./releases/download/sensor-a-models-v1/sensor_A_mlp_relu.keras) from the [trained-model release](https://github.com/shrdh/NV-PL-analysis./releases/tag/sensor-a-models-v1). The original model contents and learned weights are unchanged. The file is a release attachment, separate from this code folder. Experimental data are not included.

Place the model and original prepared CSV in this folder, then run:

```bash
python -m pip install -r requirements.txt
python mlp_relu_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_mlp_relu.keras --make-modes
```

Use the actual data path. The script loads the saved network without retraining and reconstructs preprocessing from the original training split, unless matching saved preprocessing is provided via `--preprocessing`. Preserve the original input order and selection settings. The release includes SHA256 checksums.
