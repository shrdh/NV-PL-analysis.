"""Expert-feature centered spectral cross-products followed by uncentered SVD."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

FEATURES = ["amplitude", "width", "peak_center", "debye_waller", "kl_divergence"]


def construct_profiles(spectra, features):
    centered = spectra - spectra.mean(axis=0)
    return features.T @ centered


def normalize_profiles(profiles):
    a, w, c, d, k = profiles
    denominators = [a.max(), (-w).min(), c.min(), d.min(), k.min()]
    if any(v == 0 or not np.isfinite(v) for v in denominators):
        raise ValueError("Original profile normalization has a zero or nonfinite denominator.")
    return np.vstack([a / denominators[0], (-w) / denominators[1],
                      c / denominators[2], d / denominators[3] + 0.2,
                      k / denominators[4]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--wavelengths", type=Path, required=True,
                        help="Spectral CSV whose headers after the first column supply wavelengths.")
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_expert_modes"))
    parser.add_argument("--row-start", type=int, default=10000)
    parser.add_argument("--spectral-columns-to-skip", type=int, default=3)
    parser.add_argument("--feature-columns-to-skip", type=int, default=1)
    parser.add_argument("--mode-points", type=int, default=1338,
                        help="Number of leading profile points used before SVD; 1338 reproduces the Sensor A figure setting.")
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if min(args.row_start, args.spectral_columns_to_skip, args.feature_columns_to_skip) < 0 or args.dpi < 1:
        parser.error("Invalid row/column selection or DPI.")
    if args.mode_points < 5:
        parser.error("mode-points must be at least five.")
    spectra_df = pd.read_csv(args.spectra)
    features_df = pd.read_csv(args.features)
    if len(spectra_df) != len(features_df):
        raise ValueError("CSV rows must correspond one-to-one and have the same count and order.")
    spectra_df = spectra_df.iloc[args.row_start:, args.spectral_columns_to_skip:]
    features_df = features_df.iloc[args.row_start:, args.feature_columns_to_skip:]
    missing = set(FEATURES) - set(features_df.columns)
    if missing:
        raise ValueError(f"Missing expert-feature columns: {sorted(missing)}")
    X = spectra_df.to_numpy(dtype=np.float64)
    Z = features_df.loc[:, FEATURES].to_numpy(dtype=np.float64)
    wavelength_headers = pd.read_csv(args.wavelengths, nrows=0).columns
    wavelengths = wavelength_headers[1:].to_numpy(dtype=float)
    if len(X) < 2 or X.shape[1] < 5:
        raise ValueError("At least two spectra and five wavelength columns are required.")
    if not all(np.isfinite(a).all() for a in (X, Z, wavelengths)):
        raise ValueError("Spectra, features and wavelengths must contain finite numeric values.")
    profiles = construct_profiles(X, Z)
    normalized_profiles = normalize_profiles(profiles)
    common_length = min(len(wavelengths), normalized_profiles.shape[1])
    if common_length < args.mode_points:
        raise ValueError("Input has fewer points than --mode-points; verify the dataset and selection.")
    common_length = args.mode_points
    if len(wavelengths) != normalized_profiles.shape[1]:
        print("Trimming to the common length as in the source; verify wavelength alignment.")
    wavelengths = wavelengths[:common_length]
    svd_input = normalized_profiles[:, :common_length]
    svd = TruncatedSVD(n_components=5, random_state=0)
    svd.fit(svd_input)
    directions = svd.components_.copy()
    displayed = directions.copy()
    displayed[1:3] *= -1
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "Physics_projected_profiles.npy", profiles)
    np.save(args.output / "Physics_svd_input.npy", svd_input)
    np.save(args.output / "Physics_svd_directions.npy", directions)
    np.save(args.output / "Physics_uncentered_modes.npy", displayed)
    np.save(args.output / "Physics_wavelengths_nm.npy", wavelengths)
    for i, mode in enumerate(displayed[:3]):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(wavelengths, mode, lw=1.5)
        ax.set_xlabel("Wavelength (nm)", fontsize=16)
        ax.set_ylabel("Significance (au)", fontsize=16)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=14)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(args.output / f"Physics_uncentered_mode_{i+1}_sensor_A.{ext}", dpi=args.dpi)
        plt.close(fig)
    settings = {"feature_order": FEATURES, "row_start": args.row_start,
                "spectral_columns_to_skip": args.spectral_columns_to_skip,
                "feature_columns_to_skip": args.feature_columns_to_skip,
                "n_spectra": len(X), "profile_input": "normalized",
                "wavelength_source": args.wavelengths.name,
                "original_profile_length": profiles.shape[1], "common_length": common_length,
                "cross_product": "features.T @ (spectra - spectra.mean(axis=0))",
                "decomposition": "TruncatedSVD without centering the profile matrix",
                "random_state": 0, "n_components": 5,
                "display_signs": [1, -1, -1, 1, 1],
                "plotted_modes": [1, 2, 3], "line_width": 1.5,
                "mode_points": args.mode_points,
                "wavelength_basis": "original separate reference headers; legacy manuscript labels",
                "explained_variance_ratio": svd.explained_variance_ratio_.tolist()}
    (args.output / "mode_settings.json").write_text(json.dumps(settings, indent=2))
    print("Mode shape:", displayed.shape)
    print("Explained variance ratio:", svd.explained_variance_ratio_)
    print("Outputs:", args.output.resolve())


if __name__ == "__main__":
    main()
