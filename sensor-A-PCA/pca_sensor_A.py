"""Sensor A: principal component regression and normalized PCA modes.

Manuscript: Sections 3.1, 3.3 and 3.3.1 (regression); Sections 1.1 and 1.2
and Figure 3 (mode interpretation). For PCA, principal directions give the
xMoD shapes up to a component-dependent scale. Plots retain the original
unit-length principal directions; they are not raw cross-covariance amplitudes.

Example:
    python pca_sensor_A.py --data sensor_A_spectra.csv

Input: CSV with temperature in degrees Celsius in the first column and
spectral features in the remaining columns, whose headers are wavelengths in nm.

Reading order: follow numbered Steps 1-8 in main(). See README.md for the
input format, manuscript references and instructions for other input datasets.
"""

import argparse
import hashlib
import json
import pickle
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures without requiring a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Input CSV file.")
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_pca"))
    parser.add_argument("--row-start", type=int, default=10000)
    parser.add_argument("--row-stop", type=int, default=190000,
                        help="Exclusive row limit; rows are counted after the header.")
    parser.add_argument("--components", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--pca-seed", type=int, default=None,
                        help="Optional PCA random seed; original code left this unset.")
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if not 0 <= args.row_start < args.row_stop:
        parser.error("Require 0 <= row-start < row-stop.")
    if not 0 < args.test_size < 1:
        parser.error("test-size must be between 0 and 1.")
    if args.components < 1 or args.dpi < 1:
        parser.error("components and dpi must be positive integers.")
    return args


def main():
    # =====================================================================
    # STEP 1. Load the spectral matrix and temperature labels.
    # Paper: Section 3.1; each spectrum x_j has one value per wavelength.
    # Code convention: rows = spectra, columns = wavelengths.
    # The paper's Section 1.1 matrix X instead stores spectra as columns.
    # =====================================================================
    args = parse_args()
    df = pd.read_csv(args.data, sep=",", header=0)
    if len(df) < args.row_stop:
        raise ValueError(
            f"Requested rows through {args.row_stop}, but the file has {len(df)}. "
            "Use the original full input file or explicitly adjust the row range."
        )
    if df.shape[1] < 2:
        raise ValueError("Expected a temperature column and spectral feature columns.")

    # Selection and Celsius-to-Kelvin conversion retained from the source script.
    selected = df.iloc[args.row_start:args.row_stop]
    X = selected.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(selected.iloc[:, 0], errors="raise") + 273.15
    wavelengths = X.columns.to_numpy(dtype=float)
    if not (np.isfinite(X.to_numpy()).all() and np.isfinite(y.to_numpy()).all()
            and np.isfinite(wavelengths).all()):
        raise ValueError("The selected data and wavelength headers must be finite numbers.")

    # =====================================================================
    # STEP 2. Hold out test spectra (Section 3.1).
    # No scaler is fitted for PCA. Wavelength order remains unchanged.
    # =====================================================================
    # Section 3.1: no additional normalization for PCA.
    # PCA learns its centering mean from training data only.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, shuffle=True,
        random_state=args.split_seed,
    )
    if args.components > min(X_train.shape):
        raise ValueError("PCA components exceed the training sample/feature limit.")

    # =====================================================================
    # STEP 3. Learn low-dimensional features z = F(x,p).
    # Paper: Equation (1), Sections 3.3 and 3.3.1.
    # F(x,p) = V_k (x - mean_train); V_k = pca.components_.
    # Z_train/Z_test have one row per spectrum and k columns (default k=10).
    # =====================================================================
    # Section 3.3.1: fit PCA only on training spectra, then transform test spectra.
    # Ten components and the solver defaults come from the supplied analysis code.
    pca = PCA(n_components=args.components, random_state=args.pca_seed)
    Z_train = pca.fit_transform(X_train)
    Z_test = pca.transform(X_test)

    # =====================================================================
    # STEP 4. Predict temperature T = beta^T z + alpha.
    # Paper: Equations (2)-(3), Sections 3 and 3.3.1.
    # beta = regression.coef_; alpha = regression.intercept_.
    # =====================================================================
    # Section 3.3: affine temperature regression on the retained PCA scores.
    regression = LinearRegression()
    regression.fit(Z_train, y_train)
    train_predictions = regression.predict(Z_train)
    test_predictions = regression.predict(Z_test)

    # =====================================================================
    # STEP 5. Evaluate training and held-out RMSE in Kelvin.
    # Paper: Section 3 and Table 1. This is prediction error, not sensitivity.
    # =====================================================================
    train_rmse = float(np.sqrt(mean_squared_error(y_train, train_predictions)))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, test_predictions)))

    # =====================================================================
    # STEP 6. Export the fitted pipeline, split membership and results.
    # These are reproducibility outputs; they do not alter the paper's method.
    # =====================================================================
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
    }
    metadata = {
        "sensor": "A",
        "method": "PCA followed by linear regression",
        "data_filename": args.data.name,
        "data_sha256": file_sha256(args.data),
        "row_start_inclusive": args.row_start,
        "row_stop_exclusive": args.row_stop,
        "row_numbering": "zero-based data rows, excluding the CSV header",
        "input_temperature_unit": "degrees Celsius",
        "output_temperature_unit": "Kelvin",
        "n_components": args.components, "test_fraction": args.test_size,
        "split_random_state": args.split_seed, "pca_random_state": args.pca_seed,
        "pca_svd_solver": pca.svd_solver,
        "n_train": len(X_train), "n_test": len(X_test),
        "n_features": X.shape[1],
        "training_rmse_K": train_rmse, "testing_rmse_K": test_rmse,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "plotted_quantity": "unit-length PCA principal directions",
        "plot_interpretation": "normalized PCA xMoD shapes; not raw cross-covariance amplitudes",
        "mode_normalization": "each pca.components_ row has Euclidean norm 1",
        "software_versions": versions,
    }
    with (args.output / "metrics_and_settings.json").open("w") as stream:
        json.dump(metadata, stream, indent=2)

    # Save both fitted objects: PCA directions alone cannot reproduce predictions.
    with (args.output / "pca_regression.pkl").open("wb") as stream:
        pickle.dump({
            "pca": pca, "regression": regression,
            "feature_columns": X.columns.tolist(), "metadata": metadata,
        }, stream, protocol=pickle.HIGHEST_PROTOCOL)

    for name, actual, predicted in [
        ("train", y_train, train_predictions),
        ("test", y_test, test_predictions),
    ]:
        pd.DataFrame({
            "source_row_index": actual.index.to_numpy(),
            "actual_temperature_K": actual.to_numpy(),
            "predicted_temperature_K": predicted,
        }).to_csv(args.output / f"{name}_predictions.csv", index=False)

    np.save(args.output / "pca_components.npy", pca.components_)
    np.save(args.output / "wavelengths_nm.npy", wavelengths)
    (args.output / "requirements-used.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in versions.items()
                  if name != "python") + "\n"
    )

    # =====================================================================
    # STEP 7. Plot the leading PCA modes for interpretation.
    # Paper: Sections 1.1-1.2 and the PCA row of Figure 3.
    # All k components remain in the regression; only three are displayed.
    # =====================================================================
    # Figure 3: retain the first three modes exactly as in the supplied code.
    # For exact PCA on its training set, C = scores.T @ centered_spectra
    # equals diag(singular_values**2) @ components. Thus the directions give
    # the xMoD shapes with unit-length scaling, not their raw magnitudes.
    # Randomized/approximate PCA can introduce small numerical differences.
    for i in range(min(3, args.components)):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(wavelengths, pca.components_[i])
        ax.set_xlabel("Wavelength (nm)", fontsize=16)
        ax.set_ylabel("Significance (au)", fontsize=16)
        ax.set_yticks([])  # Preserve the original plotting convention.
        ax.tick_params(axis="x", labelsize=14)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(args.output / f"pca_mode_{i + 1}.{extension}", dpi=args.dpi)
        plt.close(fig)

    # STEP 8. Report the two errors and the output location.
    print(f"Training RMSE: {train_rmse:.6f} K")
    print(f"Testing RMSE:  {test_rmse:.6f} K")
    print(f"Results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
