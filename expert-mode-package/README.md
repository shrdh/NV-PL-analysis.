# Sensor A expert-feature mode visualization

This package contains a Python script, README and requirements. Data are not
included. The script uses previously extracted expert features; it does not fit
spectral peaks or compute Debye–Waller factors or KL divergence from raw spectra.

## Calculation

Spectra are centered across observations at each wavelength. Their cross-products
with amplitude, width, peak center, Debye–Waller factor and KL divergence form five
wavelength profiles. The supplied active code then uses TruncatedSVD with five
components and random state 0, without centering the profile matrix. All five
modes are saved and plotted; the manuscript displays three. The second and third
modes are sign-reversed for display, matching the supplied code.

Centering the spectra before forming profiles and centering the profiles before
SVD are distinct operations. This script performs the former, but not the latter.
TruncatedSVD should not be described as mean-centered PCA. Explain this specific
construction in the manuscript if retaining these figures.

## Confirmed profile and wavelength inputs

The author confirmed that `amp`, `width`, `center`, `dw` and `kld` are the
normalized projected profiles. This script applies the supplied maximum/minimum
normalizations, including the +0.2 offset to the Debye–Waller profile, before
uncentered SVD. No alternative projected-profile branch is included.

Wavelengths are read from a separate spectral CSV's headers after its first
column. Only its header is read. As in the supplied code, the normalized profiles
and wavelength array are truncated to their common length before SVD. This does
not verify physical wavelength correspondence: matching column order and spectral
coverage must be checked independently. Normalized profiles with an added offset
must not be described as unchanged centered cross-products.

## Input and use

Provide two CSV files with corresponding rows in the same order. Matching row
counts are checked, but do not prove that observations are aligned; verify their
identifiers upstream. The original row selection and column exclusions are
preserved as script defaults. Numerical row bounds are not repeated here.

The spectral CSV has three leading non-spectral columns under the original
selection; remaining columns contain spectral values in the original order. The feature CSV
has one leading excluded column and must retain `amplitude`, `width`,
`peak_center`, `debye_waller`, and `kl_divergence` columns. Use `--help` to adapt
selection to a different layout. Do not apply the default selection twice to an
already prepared subset.

Use Python 3.9 with the supplied analysis-environment dependencies:

```bash
python -m pip install -r requirements.txt
python expert_modes_sensor_A.py --spectra spectral_matrix.csv --features expert_features.csv --wavelengths wavelength_reference.csv
```

The wavelength-reference CSV is the prepared spectral matrix used in your
plotting code. Its headers after the first column must be numeric wavelengths
in nm. Files are saved to `results/sensor_A_expert_modes` by default;
use `--output` to select another folder. Matching output filenames are overwritten.
Plots are saved as PNG/PDF rather than opened interactively.

Axes are `Wavelength (nm)` and `Significance (au)`, consistent with the requested
paper labels. This replaces the source snippet's `Intensity (arb. units)` label.
Here au means arbitrary units, not statistical significance or measured intensity.

## Outputs and scope

Outputs include raw cross-products, the actual SVD input, unflipped directions,
sign-adjusted displayed modes, wavelengths, five figures and analysis settings.
No commented-out alternative code is included. Tests use synthetic inputs;
experimental figures have not been independently reproduced by this package.

For Sensors B and C, provide their matching spectra and extracted expert features,
and adapt input layout, observation selection and output naming to their analyses.
