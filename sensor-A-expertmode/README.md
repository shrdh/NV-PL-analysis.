# Sensor A expert-feature mode visualization

Code for the expert-feature row of Figure 3 in *15 mK-Level Accuracy in All-Optical NV Diamond Thermometry via Interpretable Deep Learning*.

This package contains `README.md`, `expert_modes_sensor_A.py`, and `requirements.txt`. Experimental data are not included. The script uses previously extracted expert features; it does not fit spectral peaks, extract the features from raw spectra, or evaluate the expert-feature temperature-regression baseline.

## Calculation

Spectra are centered across observations at each wavelength and cross-multiplied with five expert features: amplitude, width, peak center, Debye-Waller factor, and KL divergence. The resulting profiles use the original maximum/minimum normalizations, including the +0.2 offset to the normalized Debye-Waller profile.

The first **1,338 points** of each normalized profile are used before decomposition, matching the verified Sensor A manuscript-reproduction setting. `TruncatedSVD` uses five components and `random_state=0`, without centering the profile matrix. This is uncentered SVD, not mean-centered PCA.

Modes 2 and 3 are sign-reversed. All five directions are saved as arrays; only the first three modes are plotted, with line width 1.5. Axes read **Wavelength (nm)** and **Significance (au)**. Here au denotes arbitrary units, not statistical significance or measured intensity.

## Inputs and wavelength labels

Provide the original spectral CSV, the matching extracted-feature CSV, and the prepared spectral CSV used as the wavelength reference. Spectral and feature rows must correspond one-to-one and have the same order. The feature file must contain `amplitude`, `width`, `peak_center`, `debye_waller`, and `kl_divergence` after the configured leading columns are removed.

The script preserves the original observation and column selection. Wavelength labels come from the reference CSV headers after its first column. It retains the first 1,338 profile values and reference wavelengths; insufficient input raises an error rather than silently changing that count.

**These are legacy manuscript-reproduction labels.** In the supplied Sensor A files, the first retained spectral column is 613.288264 nm, while the reference labels begin at 613.158134 nm. Keeping the original labels reproduces the existing figure convention but does not correct this wavelength offset. For a physically aligned analysis, use labels corresponding to the retained spectral columns and verify the resulting plots separately. Equal array lengths alone do not establish wavelength correspondence.

## Installation and execution

Use Python 3.9 with the versions in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
python expert_modes_sensor_A.py --spectra spectral_matrix.csv --features expert_features.csv --wavelengths wavelength_reference.csv
```

Replace the example filenames with the actual data paths. The wavelength-reference headers after the first column must be numeric wavelengths in nm. Run `--help` for configuration options. `--mode-points` defaults to 1338 and can be adapted for another verified dataset; changing it changes the SVD input.

Outputs go to `results/sensor_A_expert_modes`. Use a new `--output` directory for a new run. Matching filenames are overwritten, and an existing directory may still contain mode-4 or mode-5 figures from an older version. PNG/PDF resolution defaults to 1200 dpi; use `--dpi` to change it.

## Outputs and verification

Outputs include raw cross-products, the normalized SVD input, unflipped directions, sign-adjusted modes, wavelength labels, three PNG figures, three PDF figures, and analysis settings.

A comparison using the author's experimental inputs found that the 1,338-point calculation with line width 1.5 closely reproduces all three expert-feature curves in Figure 3 of the supplied manuscript. This is curve agreement, not a claim of pixel-identical files or validation of the wavelength-label offset. The script does not reproduce the other manuscript figures or the expert-regression RMSE in Table 1.

## Sensors B and C

Use each sensor's matching spectra and extracted features. Adapt observation selection, leading columns, `--mode-points`, and output naming to that sensor's verified analysis. Check wavelength correspondence explicitly; the Sensor A point count and legacy reference-label convention must not be assumed appropriate for Sensors B and C.
