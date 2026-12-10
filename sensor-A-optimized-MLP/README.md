# Sensor A: saved optimized MLP evaluation

Code for the analysis accompanying *15 mK-Level Accuracy in All-Optical NV Diamond
Thermometry via Interpretable Deep Learning*. This release follows the original
analysis calculations and the corresponding manuscript clarifications discussed
by the authors. Agreement with the final revised manuscript has not been checked.

The package contains only `README.md`, `optimized_mlp_sensor_A.py` and `requirements.txt`.
Experimental data and saved model weights are not included. No commented-out
alternative implementation is included.

## Prediction workflow

Training-only feature-wise min–max scaling is applied to spectra and temperature. The saved model has six sigmoid hidden layers and a linear output. Predictions are inverse-transformed to Kelvin.

The outer split is 80% training and 20% testing, shuffled with split seed 42.
RMSE is calculated from actual predictions in Kelvin. Reported manuscript errors
are not substituted for calculated values.

## Inputs and data selection

Provide the original full prepared CSV: the first column contains Celsius
temperatures and subsequent columns contain spectral values with wavelength
headers in nm. The script converts temperatures to Kelvin. Upstream preparation
of the demeaned spectral matrix is not implemented here.

Dataset-specific row selection and any observation exclusion are retained in the
Python configuration. Inspect those settings before using a different dataset.
The input must not be pre-sliced unless the configuration is adapted accordingly.
Saved-model evaluation requires the same data selection, feature order, training
split and preprocessing used to fit that model. The numeric row range is kept in
the code rather than repeated here. Selection is not silently replaced by use of
the entire CSV.

## Installation and execution

Use Python 3.9 and the versions in `requirements.txt`, based on the supplied
analysis environment. These do not guarantee identical numerical results on
all hardware.

```bash
python -m pip install -r requirements.txt
python optimized_mlp_sensor_A.py --data sensor_A_spectra.csv --model saved_model.keras
```

Supply the real paths for the external inputs. Run `--help` for available options.
Use a separate output directory for each run to preserve existing results.

## Mode figures

The final 64 hidden activations are cross-multiplied with min–max-scaled training spectra WITHOUT subtracting the spectral mean. The resulting mode matrix is centered across its rows and decomposed by SVD to obtain six PCA directions. Three are plotted, with the second sign-reversed. This reproduces the original plotting formula; it is not the centered xMoD construction.

Axes read exactly **Wavelength (nm)** and **Significance (au)**. Here au means
arbitrary units; the label does not denote a statistical significance test.
PCA/SVD signs are arbitrary. The first few direction shapes can also be sensitive
to the fitted model, preprocessing and numerical solver; exact reproduction of
existing manuscript images has not been established for every package.

Add `--make-modes` to the command to generate the figures. This loads the saved
network and does not retrain it.

## Outputs and reuse

Outputs include measured errors, predictions and model/mode artifacts as
implemented in the script. Generated outputs may contain experimental information
and are not part of this code-only distribution. Figure PDF and PNG outputs use
the same calculation.

For Sensors B and C, adapt the input-data selection, preprocessing configuration,
feature dimensions, fitted model and architecture checks where appropriate. Use
each sensor's own training statistics and a distinct output folder. Changing the
filename alone does not reproduce the other sensors' analyses.

The collection has not been rerun end-to-end on every experimental dataset.
Changes in this release were checked using focused synthetic calculations and
Python syntax checks. No manuscript revisions or GitHub uploads are performed
by these scripts.
