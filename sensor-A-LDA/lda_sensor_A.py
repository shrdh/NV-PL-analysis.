"""Sensor A LDA regression and projection-weight plots for the accompanying paper."""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def fit_regression(X_train, X_test, y_train, n_components):
    classes = np.round(y_train).astype(int)
    maximum = min(X_train.shape[1], np.unique(classes).size - 1)
    if not 1 <= n_components <= maximum:
        raise ValueError(f"LDA components must be between 1 and {maximum} for these training data.")
    lda = LinearDiscriminantAnalysis(n_components=n_components, solver="svd")
    train_latent = lda.fit_transform(X_train, classes)
    test_latent = lda.transform(X_test)
    regressor = LinearRegression().fit(train_latent, y_train)
    return lda, regressor, train_latent, test_latent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_lda"))
    parser.add_argument("--row-start", type=int, default=10000)
    parser.add_argument("--row-stop", type=int, default=190000)
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--sensor", default="A")
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if not 0 <= args.row_start < args.row_stop or args.dpi < 1:
        parser.error("Invalid row range or DPI.")
    df = pd.read_csv(args.data)
    if len(df) < args.row_stop or df.shape[1] < 2:
        raise ValueError("Input must contain the requested rows, temperature and spectral columns.")
    selected = df.iloc[args.row_start:args.row_stop]
    X = selected.iloc[:, 1:].to_numpy(dtype=np.float64)
    y = selected.iloc[:, 0].to_numpy(dtype=np.float64) + 273.15
    wavelengths = selected.columns[1:].to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (X, y, wavelengths)):
        raise ValueError("Spectra, temperatures and wavelength headers must be finite numbers.")
    X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(
        X, y, selected.index.to_numpy(), test_size=0.2, shuffle=True, random_state=42
    )
    lda, regressor, train_latent, test_latent = fit_regression(
        X_train, X_test, y_train, args.components
    )
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, latent, targets, indices in [
        ("train", train_latent, y_train, train_indices),
        ("test", test_latent, y_test, test_indices),
    ]:
        predictions = regressor.predict(latent)
        metrics[name + "_rmse_K"] = float(np.sqrt(mean_squared_error(targets, predictions)))
        print(f"{name.capitalize()} RMSE: {metrics[name + '_rmse_K']:.6f} K")
        pd.DataFrame({"source_row_index": indices, "temperature_K": targets,
                      "prediction_K": predictions}).to_csv(args.output / f"{name}_predictions.csv", index=False)
    modes = lda.scalings_[:, :train_latent.shape[1]].T.copy()
    displayed = modes[:3].copy()
    displayed[:2] *= -1
    np.save(args.output / "LDA_projection_weights.npy", modes)
    np.save(args.output / "LDA_displayed_modes.npy", displayed)
    np.save(args.output / "wavelengths_nm.npy", wavelengths)
    for i, mode in enumerate(displayed):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(wavelengths, mode)
        ax.set_xlabel("Wavelength (nm)", fontsize=16)
        ax.set_ylabel("Significance (au)", fontsize=16)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=14)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(args.output / f"LDA_mode{i+1}.{extension}", dpi=args.dpi)
        plt.close(fig)
    with (args.output / "lda_regression.pkl").open("wb") as handle:
        pickle.dump({"lda": lda, "regressor": regressor,
                     "feature_columns": selected.columns[1:].tolist()}, handle)
    settings = {
        "sensor": args.sensor, "row_slice": [args.row_start, args.row_stop],
        "n_features": X.shape[1], "n_train": len(X_train), "n_test": len(X_test),
        "split_seed": 42, "test_fraction": 0.2, "additional_scaling": None,
        "class_labels": "numpy.round(temperature_K).astype(int)",
        "n_components": args.components, "solver": "svd", "metrics": metrics,
        "mode_formula": "lda.scalings_[:, :n_components].T",
        "display_signs": [-1, -1, 1][:len(displayed)],
    }
    (args.output / "analysis_settings.json").write_text(json.dumps(settings, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
