# Sensor A: saved CNN evaluation and mode visualization

Companion code for the Sensor A CNN analysis in *15 mK-Level Accuracy in
All-Optical NV Diamond Thermometry via Interpretable Deep Learning*.

This code-only package contains three files: this README, `cnn_sensor_A.py`, and
`requirements.txt`. Data, model weights, and saved preprocessing are not included.
It evaluates an existing trained model; it does not train or tune a CNN.
The original internal "Sensor2" folder corresponds to Sensor A in this workflow.

## Connection to the manuscript

| Paper location | Code operation |
| --- | --- |
| Section 3.1 | Original row selection, 80:20 spectrum-level split, training-only wavelength-wise z-score normalization |
| Sections 3.5/3.5.1; Figure 7(b) in the supplied PDF | Load the saved convolution/pooling/Flatten/Dense architecture |
| Table 1 | Compute temperature RMSE in Kelvin on held-out spectra |
| Sections 1.1/1.2; CNN row of Figure 3 | Construct modes from Flatten activations and standardized training spectra, apply PCA, plot three directions |

**Manuscript clarification:** the supplied figure-generation code extracts the
Flatten layer, not the final hidden Dense layer or scalar output. It therefore
does not match the manuscript's description of CNN modes as coming from the
"final layer of neurons." This release preserves the actual supplied analysis.
The CNN figure description should identify the Flatten layer and standardized
spectral basis. No silent layer substitution is performed.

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

## Required external inputs

1. The trained `.keras` model. The original filename is
   `sensor2_ramp_up_model.keras`; a renamed copy is acceptable.
2. The original full prepared spectral CSV, retaining its row order. The original
   filename is `demeaned_data_matrix_first_cycle_week1` (no extension required).
   Its first column contains Celsius temperatures; the remaining 1340 columns
   are spectral intensities with wavelength headers in nm. The supplied headers
   span approximately 613.1581-786.4136 nm. Do not substitute a nominal wavelength
   grid or already-standardized spectra.
3. Optionally, the original `sensor_A_cnn_preprocessing.npz`, containing `mean`,
   `std`, and `feature_columns`. Without this file, the code reconstructs these
   statistics from the original training split. This is valid only for the same
   input contents, row order, selection and split used during model training.

No download URL is supplied by this code-only release. Readers must obtain the
external files to run it. The original model file is about 690 MB; publish it
through an appropriate large-file archive and provide access alongside the code.
An accessible script alone does not provide the saved weights or experimental data.

The input is a prepared "demeaned" matrix. Upstream demeaning/background
correction is not implemented or independently verified in this package.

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

The author reported a loaded-model testing RMSE of **0.446467 K**, rounding to
Table 1's **0.45 K** for Sensor A. This is an author-reported verification result,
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
architecture checks when adapting the code to a different model. The fixed
1340-feature and parameter-count checks intentionally identify this Sensor A
model. A change of filename alone does not reproduce another sensor's analysis.

This package does not include the training procedure, the other sensors' models,
or the paper's complete figures. No software reuse license is bundled.
