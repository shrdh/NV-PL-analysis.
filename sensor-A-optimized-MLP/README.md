# Sensor A: Optimized MLP Evaluation

Code accompanying *15 mK-Level Accuracy in All-Optical NV Diamond Thermometry via Interpretable Deep Learning*.

This package evaluates a saved optimized MLP and optionally generates mode figures using the supplied original plotting calculation. 

The package contains:

- `README.md`
- `optimized_mlp_sensor_A.py`
- `requirements.txt`

Experimental data and saved model weights are not included.

## Model architecture

The model accepts 1,340 spectral features and predicts one scaled temperature value.

| Layer | Number of units | Activation |
| --- | ---: | --- |
| Input | 1340 | — |
| Hidden Dense 1 | 1000 | Sigmoid |
| Hidden Dense 2 | 500 | Sigmoid |
| Hidden Dense 3 | 250 | Sigmoid |
| Hidden Dense 4 | 150 | Sigmoid |
| Hidden Dense 5 | 75 | Sigmoid |
| Hidden Dense 6 | 64 | Sigmoid |
| Output Dense | 1 | Linear |

All Dense layers include biases.

- Hidden layers: 6
- Network parameters: 2,020,654, excluding optimizer-state variables
- Input shape: `(samples, 1340)`
- Output shape: `(samples, 1)`

Predicted temperatures are inverse-transformed from the scaled target space to Kelvin. The final 64-unit hidden layer supplies the activations used for mode visualization.

The script loads an existing trained model; it does not retrain the network.

## Prediction workflow

Training-only feature-wise min–max scaling is applied to the spectra and temperature targets. The same fitted transformations are applied to the test set.

The training/test split is 80%/20%, with shuffling enabled and split seed 42.

Predictions are inverse-transformed to Kelvin before calculating RMSE. Errors are computed from actual predictions; manuscript values are not substituted for calculated results.

## Inputs and data selection

Provide the original prepared CSV:

- First column: temperature in Celsius.
- Remaining columns: spectral values with wavelength headers in nm.

The script converts temperatures to Kelvin. Upstream preparation of the demeaned spectral matrix is not implemented here.

Dataset-specific row selection and observation exclusion remain in the Python configuration. Inspect these settings before using a different dataset. If the input is already restricted to the analysis subset, adapt the selection settings accordingly.

Saved-model evaluation requires the same observations, feature order, training split and preprocessing used for the original model.

## Installation and execution

Use Python 3.9 and the versions listed in `requirements.txt`, based on the supplied analysis environment. Identical numerical results across different hardware are not guaranteed.

```bash
python -m pip install -r requirements.txt
python optimized_mlp_sensor_A.py --data sensor_A_spectra.csv --model saved_model.keras
```

Replace the example paths with the actual external files.

To inspect available options:

```bash
python optimized_mlp_sensor_A.py --help
```

Use a separate output directory for each run to preserve previous results.

## Mode figures

The final 64 hidden activations are cross-multiplied with min–max-scaled training spectra without subtracting the spectral mean.

The resulting mode matrix is centered across its rows and decomposed using SVD to obtain six principal-component directions. The first three are plotted, with the second direction sign-reversed for display.

This preserves the supplied original plotting formula. It differs from constructing centered xMoDs before decorrelation.

Axes are labelled:

- Wavelength (nm)
- Significance (au)

Here, “au” denotes arbitrary units, not statistical significance. PCA/SVD signs are arbitrary. Numerical details can vary with preprocessing, the fitted model and software environment.

To generate mode figures:

```bash
python optimized_mlp_sensor_A.py --data sensor_A_spectra.csv --model saved_model.keras --make-modes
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

Download [sensor_A_optimized_mlp.keras](https://github.com/shrdh/NV-PL-analysis./releases/download/sensor-a-models-v1/sensor_A_optimized_mlp.keras) from the [trained-model release](https://github.com/shrdh/NV-PL-analysis./releases/tag/sensor-a-models-v1). The original model contents and learned weights are unchanged. The file is a release attachment, separate from this code folder. Experimental data are not included.

Place the model and original prepared CSV in this folder, then run:

```bash
python -m pip install -r requirements.txt
python optimized_mlp_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_optimized_mlp.keras --make-modes
```

Use the actual data path. The script loads the saved network without retraining and reconstructs preprocessing from the original training split, unless matching saved preprocessing is provided via `--preprocessing`. Preserve the original input order and selection settings. The release includes SHA256 checksums.
