# Sensor A: saved seed-8 autoencoder evaluation

Code accompanying *15 mK-Level Accuracy in All-Optical NV Diamond Thermometry via Interpretable Deep Learning*.

This package evaluates the saved seed-8 autoencoder and its fitted linear temperature regressor without retraining. Seed 8 identifies the run the author used for the table result. The train/test split uses seed 42 independently of the network seed.

## Download the saved model

Download these three files from the [Sensor A seed-8 autoencoder release](https://github.com/shrdh/NV-PL-analysis./releases/tag/sensor-a-autoencoder-seed8-v1):

- [sensorA_autoencoder_seed8.keras](https://github.com/shrdh/NV-PL-analysis./releases/download/sensor-a-autoencoder-seed8-v1/sensorA_autoencoder_seed8.keras): trained encoder and decoder.
- [sensorA_AE_regressor_seed8.pkl](https://github.com/shrdh/NV-PL-analysis./releases/download/sensor-a-autoencoder-seed8-v1/sensorA_AE_regressor_seed8.pkl): fitted latent-to-temperature regression.
- [sensorA_AE_scaling_seed8.pkl](https://github.com/shrdh/NV-PL-analysis./releases/download/sensor-a-autoencoder-seed8-v1/sensorA_AE_scaling_seed8.pkl): global training minimum and maximum.

Keep these filenames and place them together in a folder named `saved_sensorA_AE_seed8`. Their contents are unchanged from the author's saved files. The release includes SHA256 checksums. Load pickle files only from a trusted source.

Experimental spectra and temperature arrays are not included. The release does not contain `X_train.npy`, `X_test.npy`, `y_train.npy`, or `y_test.npy`.

## Installation and execution

Use Python 3.9 and the versions in `requirements.txt`. From this script's folder:

```bash
python -m pip install -r requirements.txt
python autoencoder_sensor_A.py --data sensor_A_spectra.csv --artifacts saved_sensorA_AE_seed8 --make-modes
```

Replace the CSV path with the actual input. Evaluation is the default; this command does not train a network or refit the regression. Outputs go to `results/sensor_A_autoencoder`. Use `--output` for a different destination. Reusing an output folder overwrites matching evaluation and figure outputs.

## Inputs and prediction workflow

Provide the original full prepared CSV: Celsius temperature in its first column, followed by 1,340 spectral columns with numeric wavelength headers in nm. The script converts temperatures to Kelvin. It preserves the original observation selection in the Python code, recreates the shuffled 80%/20% split with seed 42, and uses float32 arrays for temperature evaluation, as in the supplied seed-8 script. Upstream preparation of the demeaned spectra is not implemented here.

Use the same input observations and wavelength order as the saved model. The original scaling pickle contains only a global minimum and maximum, not wavelength headers, so it cannot independently verify column order.

Prediction uses the saved global training minimum and maximum to scale both subsets. The encoder supplies five latent values per spectrum; the saved affine regression predicts temperature in Kelvin. RMSE is computed from predictions rather than replaced by manuscript values.

Evaluation of the saved model on the author's saved train/test arrays gave training RMSE **1.076262 K** and testing RMSE **1.076332 K**. These are values for this saved run, not averages over repeated training runs. The updated script was also run on the original full prepared CSV with the published artifacts: it reproduced both RMSEs to six decimal places and generated all three PNG/PDF mode plots (validation run at 150 dpi).

## Model architecture

- Encoder: 1340 input features → 1350 → 650 → 350 → 175 → 56 → 20 → 5 latent units.
- Decoder: 5 → 20 → 56 → 175 → 350 → 650 → 1350 → 1340 reconstructed features.
- Hidden Dense layers use ReLU. The latent and reconstruction outputs are linear.
- A separate linear regression maps latent activations to temperature.

## Mode figures

The original plotting snippet passes the first 1,000 **unscaled** training spectra to the encoder. The script follows that calculation by default, while temperature prediction continues to use scaled spectra. Unscaled spectra here means the prepared spectral values before global min–max normalization, not raw instrument readings.

Pearson correlations are calculated between each wavelength and each of the five latent activations. PCA across the five correlation profiles produces three directions. The first direction is sign-reversed for display. Zero-variance correlations are set to zero, matching the supplied plotting code. These are correlation-derived modes, not unnormalized centered cross-products.

Axes are **Wavelength (nm)** and **Significance (au)**. Here au denotes arbitrary units. Three PNG and three PDF figures are saved, along with mode arrays and wavelength values. The default resolution is 1200 dpi; use `--dpi` to change it.

`--plot-input unscaled` is the default. `--plot-input scaled` is available for an alternative analysis and should not be used to claim reproduction of the supplied unscaled-input plotting calculation. Exact agreement with the manuscript images has not been established by this update; component signs and numerical details may vary.

## Optional training

To train a new model explicitly:

```bash
python autoencoder_sensor_A.py --data sensor_A_spectra.csv --mode train --seed 8 --output results/new_seed8_run
```

Training uses Adam with learning rate 0.0001, reconstruction MSE, 50 epochs, batch size 256, a 10% internal validation subset, and final-epoch weights without early stopping. Training fits a new linear regression and saves model, regression, and preprocessing artifacts in the output folder. Seed 8 alone does not guarantee identical weights across environments; use the published saved artifacts for evaluation of the original run.

To evaluate artifacts generated by this script, use `--mode evaluate --output results/new_seed8_run` without `--artifacts`. The original published files use `--artifacts` as shown above.

## Sensors B and C

Use each sensor's own prepared dataset, verified observation selection, wavelength order, trained model, regression, and preprocessing. Adapt input dimensions and architecture where needed. Changing only the filename does not reproduce another sensor's analysis. Save each sensor's outputs in a separate folder.
