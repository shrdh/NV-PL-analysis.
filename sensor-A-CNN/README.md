# Sensor A:  CNN evaluation and mode visualization

Companion code for the Sensor A CNN analysis in *15 mK-Level Accuracy in
All-Optical NV Diamond Thermometry via Interpretable Deep Learning*.

This code-only package contains three files: this README, `cnn_sensor_A.py`, and
`requirements.txt`. Data, model weights, and saved preprocessing are not included.
It evaluates an existing trained model; it does not train or tune a CNN.

## Connection to the manuscript

| Paper location | Code operation |
| --- | --- |
| Section 3.1 | Original row selection, 80:20 spectrum-level split, training-only wavelength-wise z-score normalization |
| Sections 3.5/3.5.1; Figure 7(b) in the supplied PDF | Load the saved convolution/pooling/Flatten/Dense architecture |
| Table 1 | Compute temperature RMSE in Kelvin on held-out spectra |
| Sections 1.1/1.2; CNN row of Figure 3 | Construct modes from Flatten activations and standardized training spectra, apply PCA, plot three directions |


Suggested CNN-specific caption wording:

> For the CNN, xMoDs were constructed from Flatten-layer activations and
> z-score-normalized training spectra. PCA was applied to the resulting mode
> matrix, and the first three principal-component directions are displayed as
> decorrelated modes with unit-length scaling. The vertical axis denotes mode
> amplitude in arbitrary units, not statistical significance.

## Saved model architecture

Input shape: `(samples, 1340, 1)`. Output: one temperature in Kelvin.
Total model parameters: **57,508,890**.

| Operation | Configuration | Output per spectrum |
| --- | --- | --- |
| Conv1D | 64 filters | 1338 x 64 |
| MaxPooling1D | Pool size 2 | 669 x 64 |
| Conv1D | 128 filters | 667 x 128 |
| MaxPooling1D | Pool size 2 | 333 x 128 |
| Conv1D | 256 filters | 331 x 256 |
| MaxPooling1D | Pool size 2 | 165 x 256 |
| Conv1D | 512 filters | 163 x 512 |
| MaxPooling1D | Pool size 2 | 81 x 512 |
| Flatten | Preserve channels-last ordering | 41472 |
| Dense | ReLU | 1350 |
| Dense | ReLU | 650 |
| Dense | ReLU | 175 |
| Dense | ReLU | 56 |
| Dense | ReLU | 20 |
| Dense | Linear | 1 |

All convolutions use kernel size 3, stride 1, valid padding, dilation 1, one group,
ReLU activation and a bias. Pooling uses stride 2 and valid padding. All Dense
layers use a bias. These settings were supplied from the loaded model and checked
against its saved architecture metadata. Training epochs, optimizer settings,
callbacks and training batch size are not inferred from this information.



## Installation and use

The reported prediction environment is Python 3.9.6, TensorFlow 2.16.2, NumPy
1.26.4, pandas 2.2.3 and scikit-learn 1.6.1. The model archive records Keras 3.8.0.
The plotting dependency version is from the available local analysis environment.

```bash
python -m pip install -r requirements.txt
python cnn_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_cnn.keras
```

Supply actual file locations; these filenames are examples, not bundled files.
Quote paths containing spaces. When original preprocessing is saved:

```bash
python cnn_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_cnn.keras --preprocessing sensor_A_cnn_preprocessing.npz
```

To additionally compute training RMSE and produce the CNN mode figures:

```bash
python cnn_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_cnn.keras --make-modes --evaluate-train
```

Run `python cnn_sensor_A.py --help` for options. No `.fit()` call is made on the
CNN; only the separate visualization PCA is fitted when `--make-modes` is used.

## Preserved analysis settings

- 144000 training spectra, 36000 testing spectra; shuffle enabled, split seed 42.
- Mean/std computed per wavelength on training spectra only; std uses `ddof=0`.
- Test spectra use the same training statistics. Zero std values cause an error.
- Celsius targets are converted to Kelvin by adding 273.15; no target scaling.
- Prediction batch size defaults to 256; this is not a claimed training setting.

The author reported a loaded-model testing RMSE of 0.446467 K, rounding to
Table 1's 0.45 K for Sensor A. This is an author-reported verification result,
not an experimental run newly performed with this release. Table 1 also reports
0.44 K training RMSE; use `--evaluate-train` to compute the actual loaded-model
training result. Computed errors are never replaced with these reference values.

Package checks successfully loaded the actual saved model and evaluated a small
synthetic dataset in the listed core software environment. Separate checks verified
that batched prediction and mode accumulation agree with their full-array
equivalents. Synthetic errors are not scientific results. The complete experimental
evaluation and full Figure 3 mode calculation have not been rerun for this release.

## Figure computation in detail

With rows representing training spectra, let X_std be the standardized spectral
matrix and A the Flatten activations. The original calculation is:

```text
X_std: 144000 x 1340
A:     144000 x 41472
M = A.T @ X_std: 41472 x 1340
```

Training-standardized spectra have zero feature means, up to numerical precision.
M therefore uses the centered, standardized spectral basis. No division by sample
count is applied. This distinction from unstandardized spectral amplitudes is
preserved. PCA treats the 41472 rows of M as samples and wavelength columns as
features; it centers across mode rows and retains six components. The first three
rows of `pca.components_` are plotted, and only the first plotted row is negated,
as in the original plotting code. All are unit-length directions, not intensities.

This implementation accumulates M in batches to avoid retaining the complete
activation matrix (about 24 GB in float32). The resulting M still occupies about
445 MB in float64, and PCA requires additional memory. The full mode analysis is
computationally substantial and is optional. Batch accumulation is algebraically
equivalent but can introduce small floating-point differences. The original PCA
solver is automatic and its random state unset; `--mode-pca-seed` is available for
new seeded runs. Signs and small numerical details can vary across PCA runs.

## Outputs

All outputs go to `results/sensor_A_cnn/` unless `--output` is supplied. Reusing
the same directory overwrites files with matching names.

- `test_predictions.csv`: true/predicted Kelvin values and original row indices.
- `train_predictions.csv`: produced with `--evaluate-train`.
- `evaluation.json`: computed errors, settings, software versions and file checksums.
- `model_architecture.json`: configuration exported from the loaded model.
- `sensor_A_cnn_preprocessing.npz`: mean, std and ordered feature headers.
- With `--make-modes`: constructed mode matrix, six PCA directions, the three
  displayed directions, wavelengths, mode settings, and three PNG/PDF figures.

## Sensors B and C

Use each sensor's own trained model, original preprocessing, input format, row
selection and wavelength order. Change the Sensor A metadata/output label and
architecture checks when adapting the code to a different model. 

## Download the trained Sensor A model

Download [sensor_A_cnn.keras](https://github.com/shrdh/NV-PL-analysis./releases/download/sensor-a-models-v1/sensor_A_cnn.keras) from the [trained-model release](https://github.com/shrdh/NV-PL-analysis./releases/tag/sensor-a-models-v1). The original model contents and learned weights are unchanged. The file is a release attachment, separate from this code folder. Experimental data are not included.

Place the model and original prepared CSV in this folder, then run:

```bash
python -m pip install -r requirements.txt
python cnn_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_cnn.keras --make-modes
```

Use the actual data path. The script loads the saved network without retraining and reconstructs preprocessing from the original training split, unless matching saved preprocessing is provided via `--preprocessing`. Preserve the original input order and selection settings. The release includes SHA256 checksums.
