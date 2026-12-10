# Sensor A: PCA-based temperature regression

Code accompanying the Sensor A principal component regression analysis in
*15 mK-Level Accuracy in All-Optical NV Diamond Thermometry via Interpretable
Deep Learning*.

This package contains only `README.md`, `pca_sensor_A.py`, and `requirements.txt`.
Experimental data and pretrained models are not included. The analysis uses the
Sensor A settings supplied by the authors; its original internal data-folder name
was "Sensor2". This package uses the manuscript name, Sensor A.

## Method and connection to the paper

The workflow follows Sections 3.1, 3.3 and 3.3.1:

1. Read spectral features and measured temperatures; convert Celsius to Kelvin.
2. Select the original data rows and split spectra into 80% training and 20% testing.
3. Fit PCA on training spectra only, retaining 10 components. No additional
   normalization is applied; PCA subtracts the training-set feature means.
4. Transform test spectra using the fitted PCA.
5. Fit linear regression from training PCA scores to temperature and predict
   temperatures for both subsets.
6. Calculate training and testing RMSE in Kelvin, the metric used in Table 1.
7. Plot the first three PCA modes for the PCA portion of Figure 3.

The script contains matching numbered steps with references to the paper.
Its rows represent spectra and its columns represent wavelengths. The paper's
Section 1.1 uses the transposed convention, with spectra as columns.

For Equations (1)-(3), `pca.transform` implements the learned feature map F;
`Z_train` and `Z_test` contain the feature vectors z. `regression.coef_` and
`regression.intercept_` represent beta and alpha in T = beta^T z + alpha.

## Input file

Supply a comma-separated file with a header row:

- First column: measured temperature in degrees Celsius.
- Remaining columns: spectral intensities, with numeric wavelength headers in nm.
- Each data row: one spectrum. Preserve the original row and wavelength order.
- The Sensor A analysis uses 1,340 spectral features. The script reads the feature
  count from the input file rather than hard-coding it.

The original input was named `demeaned_data_matrix_first_cycle_week1`. The script
starts from this prepared spectral matrix and does not implement its upstream
demeaning/background correction. Such upstream processing is not verified here;
the input should not be assumed to be unprocessed raw spectra. No dataset or
public dataset link is supplied by this code-only package.

## Install and run

The package was checked with Python 3.9.6 and the versions pinned in
`requirements.txt`. These describe the code-validation environment, not a claim
that the original manuscript results were generated with exactly these versions.

From the extracted package folder:

```bash
python -m pip install -r requirements.txt
python pca_sensor_A.py --data sensor_A_spectra.csv
```

Replace the input argument with the location of your actual file. The filename
may differ and need not have a `.csv` extension. Quote paths containing spaces.
No edits to the Python file are required. To see all options:

```bash
python pca_sensor_A.py --help
```

## Settings retained from the supplied Sensor A analysis

| Setting | Value |
| --- | --- |
| Selected spectra | 180,000 when using the full original input |
| Training / testing | 80% / 20%, shuffled |
| Split random state | 42 |
| PCA components used for regression | 10 |
| PCA modes displayed | First 3 |
| Additional feature/target scaling | None |
| Input/output temperature units | Celsius / Kelvin |
| PCA solver / random state | `auto` / unset, as in the original code |

The split fraction and training-only fitting follow the manuscript. The component
count, row bounds, and split seed are retained from the supplied analysis code.
All ten components enter the regression even though only three are displayed.
The split holds out spectra, not entire temperatures or experimental cycles.

**Adapting the input:** adjust the input-file path, row-selection range, and
column arrangement to match your dataset. For PCA these are data-format and
analysis-configuration settings, not a neural-network architecture. The first
column must contain Celsius temperatures; do not supply Kelvin labels without
changing the conversion. Do not change the Sensor A defaults when attempting to
reproduce that original analysis. If the file is already restricted to the analysis subset, adapt the selection
settings to avoid selecting it a second time. A run on a different sensor is a new analysis;
the default Sensor A label and manuscript comparison no longer apply.

## Results and saved models

The default output directory is `results/sensor_A_pca/`. Use `--output` to choose
a different directory. Reusing a directory overwrites files with the same names.

- `metrics_and_settings.json`: computed RMSE, settings, dataset checksum and versions.
- `pca_regression.pkl`: fitted PCA and linear regression, feature order and metadata.
- `train_predictions.csv` and `test_predictions.csv`: actual/predicted temperatures
  in Kelvin and source row indices identifying the split.
- `pca_components.npy` and `wavelengths_nm.npy`: all retained modes and wavelengths.
- `pca_mode_1`, `pca_mode_2`, `pca_mode_3`: PNG and PDF plots.
- `requirements-used.txt`: versions recorded during your run.

Table 1 of the supplied manuscript reports Sensor A PCA RMSE of 0.41 K for
training and 0.40 K for testing. These are reference values from the paper, not
results verified by this package. The code computes its errors from the input;
it does not substitute the reported values. Validation has used synthetic data
only, including a check that reloaded estimators reproduce their predictions.

## Interpreting the PCA modes in Figure 3

The plots retain the original `pca.components_` vectors, each with unit Euclidean
norm. For exact PCA on its training set, the paper's unnormalized xMoD matrix
has rows proportional to these vectors:

```text
C = scores.T @ centered_spectra
C[i, :] = singular_values[i]**2 * components[i, :]
```

The displayed PCA modes therefore show the xMoD shapes with unit-length scaling,
not raw cross-covariance magnitudes. The label is "Significance (au)";
"arb. units" means arbitrary units, not astronomical units. Values do not denote
statistical significance. This scaling convention should also be explicit in
the figure caption. PCA signs are arbitrary, and an approximate numerical solver
can introduce small differences from the exact identity above.

## Reuse without retraining

Use the same preprocessing and wavelength order. Load only trusted pickle files
and use compatible software versions:

```python
import pickle
import pandas as pd

with open("results/sensor_A_pca/pca_regression.pkl", "rb") as file:
    saved = pickle.load(file)

spectra = pd.read_csv("spectra_to_predict.csv")
X = spectra.loc[:, saved["feature_columns"]]
temperature_K = saved["regression"].predict(saved["pca"].transform(X))
```

The PCA random state was not fixed in the original script. Automatic solver
selection may depend on data shape and scikit-learn version, and randomized PCA
can produce small run-to-run differences. Saving a verified fitted pipeline
preserves that particular result. `--pca-seed` is available for explicitly seeded
new runs; it was not part of the original settings.

This release covers Sensor A PCA only, not the paper's complete collection of
sensors, models or figures. No software reuse license is bundled; publishing the
files alone does not grant an open-source license.
