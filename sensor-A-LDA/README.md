# Sensor A: LDA regression

Code for the analysis accompanying *15 mK-Level Accuracy in All-Optical NV Diamond
Thermometry via Interpretable Deep Learning*. This release follows the original
analysis calculations and the corresponding manuscript clarifications discussed
by the authors. 

The package contains only `README.md`, `lda_sensor_A.py` and `requirements.txt`.
Experimental data and saved model weights are not included. No commented-out
alternative implementation is included.

## Prediction workflow

No additional scaling. Training Kelvin temperatures are rounded to integer classes. LDA with eight components and the SVD solver is fitted on training spectra, followed by affine linear regression onto continuous Kelvin temperatures.

The outer split is 80% training and 20% testing, shuffled with split seed 42.
RMSE is calculated from actual predictions in Kelvin. Reported manuscript errors
are not substituted for calculated values.


## Installation and execution

Use Python 3.9 and the versions in `requirements.txt`, based on the supplied
analysis environment. These do not guarantee identical numerical results on
all hardware.

```bash
python -m pip install -r requirements.txt
python lda_sensor_A.py --data sensor_A_spectra.csv
```

Supply the real paths for the external inputs. Run `--help` for available options.
Use a separate output directory for each run to preserve existing results.


## Outputs and reuse

Outputs include measured errors, predictions and model/mode artifacts as
implemented in the script. Generated outputs may contain experimental information
and are not part of this code-only distribution. Figure PDF and PNG outputs use
the same calculation.

For Sensors B and C, adapt the input-data selection, preprocessing configuration,
feature dimensions, fitted model and architecture checks where appropriate. Use
each sensor's own training statistics and a distinct output folder. Changing the
filename alone does not reproduce the other sensors' analyses.
