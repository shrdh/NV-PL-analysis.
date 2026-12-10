"""Sensor A saved ReLU MLP: evaluation and final-hidden-layer xMoD plots.

No neural-network training. External model and prepared spectral CSV required.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def select_data(path, row_start, row_stop, excluded_row):

    df = pd.read_csv(path)
    if df.shape[1] != 1341:
        raise ValueError("Expected temperature followed by 1340 spectral columns.")
    if excluded_row not in df.index:
        raise ValueError("Requested excluded original row is missing.")
    filtered = df.drop(index=excluded_row)
    if len(filtered) < row_stop:
        raise ValueError("Not enough rows after exclusion for the original selection.")
    selected = filtered.iloc[row_start:row_stop]
    X = selected.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(selected.iloc[:, 0], errors="raise") + 273.15
    if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y).all():
        raise ValueError("Selected spectra and temperatures must be finite.")
    return X, y, len(df)


def standardize(frame, mean, std):
    values = (frame.to_numpy(dtype=np.float64) - mean) / std
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite standardized input.")
    return values


def predict_batches(model, frame, mean, std, batch_size):
    predictions = []
    for start in range(0, len(frame), batch_size):
        batch = standardize(frame.iloc[start:start + batch_size], mean, std)
        predictions.append(np.asarray(model(batch.astype(np.float32), training=False)).ravel())
    return np.concatenate(predictions)


def construct_modes(extractor, frame, mean, std, batch_size):
    """Section 1.1: C = Z @ X_centered.T, using spectra as rows here.

    F receives standardized spectra (Section 3.1). Center those spectra across
    training observations explicitly; do not center each inference batch alone.
    """
    spectral_sum = np.zeros(frame.shape[1], dtype=np.float64)
    for start in range(0, len(frame), batch_size):
        batch = standardize(frame.iloc[start:start + batch_size], mean, std)
        spectral_sum += batch.sum(axis=0)
    spectral_mean = spectral_sum / len(frame)
    modes = None
    for start in range(0, len(frame), batch_size):
        batch = standardize(frame.iloc[start:start + batch_size], mean, std)
        activations = np.asarray(extractor(batch.astype(np.float32), training=False))
        centered_spectra = batch - spectral_mean
        part = activations.astype(np.float64).T @ centered_spectra
        modes = part if modes is None else modes + part
    if not np.isfinite(modes).all():
        raise ValueError("Nonfinite mode matrix; no artificial replacement is applied.")
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--preprocessing", type=Path,
                        help="Optional NPZ with mean, std and feature_columns.")
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_mlp_relu"))
    parser.add_argument("--row-start", type=int, default=10000)
    parser.add_argument("--row-stop", type=int, default=190000)
    parser.add_argument("--exclude-row", type=int, default=111097)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--make-modes", action="store_true")
    parser.add_argument("--mode-pca-seed", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if not 0 <= args.row_start < args.row_stop or args.batch_size < 1 or args.dpi < 1:
        parser.error("Invalid selection bounds, batch size or DPI.")

    import tensorflow as tf
    import keras


    X, y, source_rows = select_data(args.data, args.row_start, args.row_stop, args.exclude_row)
    wavelengths = X.columns.to_numpy(dtype=float)
    if not np.isfinite(wavelengths).all():
        raise ValueError("Expected finite numeric wavelength headers in nm.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )


    if args.preprocessing:
        with np.load(args.preprocessing, allow_pickle=False) as saved:
            if saved["feature_columns"].tolist() != X.columns.tolist():
                raise ValueError("Saved wavelength headers/order do not match the data.")
            mean = np.asarray(saved["mean"], dtype=np.float64)
            std = np.asarray(saved["std"], dtype=np.float64)
    else:
        mean = np.asarray(np.mean(X_train, axis=0), dtype=np.float64)
        std = np.asarray(np.std(X_train, axis=0, ddof=0), dtype=np.float64)
    if mean.shape != (1340,) or std.shape != (1340,):
        raise ValueError("Expected 1340 training means and standard deviations.")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid preprocessing statistics or zero-variance feature.")


    model = tf.keras.models.load_model(args.model, compile=False)
    dense = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
    if (tuple(model.input_shape[1:]) != (1340,) or tuple(model.output_shape[1:]) != (1,)
            or model.count_params() != 3817594
            or [layer.units for layer in dense] != [1340, 1000, 500, 250, 150, 75, 64, 1]
            or [layer.get_config()["activation"] for layer in dense] != ["relu"] * 7 + ["linear"]):
        raise ValueError("Saved model does not match the supplied Sensor A ReLU MLP.")


    args.output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, frame, target in [("train", X_train, y_train), ("test", X_test, y_test)]:
        predicted = predict_batches(model, frame, mean, std, args.batch_size)
        metrics[f"{name}_rmse_K"] = float(np.sqrt(mean_squared_error(target, predicted)))
        pd.DataFrame({"source_row_index": target.index,
                      "actual_temperature_K": target.to_numpy(),
                      "predicted_temperature_K": predicted}).to_csv(
            args.output / f"{name}_predictions.csv", index=False)
        print(f"{name.capitalize()} RMSE: {metrics[f'{name}_rmse_K']:.6f} K", flush=True)
    np.savez(args.output / "sensor_A_mlp_relu_preprocessing.npz",
             mean=mean, std=std, feature_columns=np.asarray(X.columns, dtype=str))
    settings = {
        "sensor": "A", "data_filename": args.data.name, "model_filename": args.model.name,
        "source_rows": source_rows, "excluded_original_row": args.exclude_row,
        "selection": [args.row_start, args.row_stop],
        "selection_order": "read full CSV, drop original row, then positional slice",
        "test_fraction": 0.2, "split_seed": 42, "std_ddof": 0,
        "preprocessing_source": "saved statistics" if args.preprocessing else "original training split",
        "n_train": len(X_train), "n_test": len(X_test), "metrics": metrics,
        "software": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "keras": keras.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (args.output / "evaluation.json").write_text(json.dumps(settings, indent=2))
    (args.output / "model_architecture.json").write_text(model.to_json())


    if args.make_modes:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt


        actual_mean = np.asarray(X_train.mean(axis=0), dtype=np.float64)
        if np.max(np.abs((actual_mean - mean) / std)) > 1e-6:
            raise ValueError("Training spectra are not centered by the supplied statistics; check the split.")
        extractor = tf.keras.Model(model.inputs[0], dense[-2].output)
        modes = construct_modes(extractor, X_train, mean, std, args.batch_size)
        pca = PCA(n_components=6, random_state=args.mode_pca_seed)
        pca.fit(modes)
        displayed = pca.components_[:3].copy()
        displayed[1] *= -1
        np.save(args.output / "MLP_constructed_modes.npy", modes)
        np.save(args.output / "MLP_de_correlated_modes.npy", pca.components_)
        np.save(args.output / "MLP_displayed_modes.npy", displayed)
        np.save(args.output / "wavelengths_nm.npy", wavelengths)
        for i, mode in enumerate(displayed):
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(wavelengths, mode)
            ax.set_xlabel("Wavelength (nm)", fontsize=16)
            ax.set_ylabel("Significance (au)", fontsize=16)
            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=14)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(args.output / f"MLP_de_correlated_mode_{i+1}_sensor_A.{ext}", dpi=args.dpi)
            plt.close(fig)
        (args.output / "mode_settings.json").write_text(json.dumps({
            "layer": dense[-2].name, "mode_shape": list(modes.shape),
            "spectral_basis": "training-standardized spectra (zero mean per wavelength)",
            "formula": "hidden_activations.T @ (standardized_training_spectra - training_spectral_mean)",
            "centering_axis": "training observations, separately for each wavelength",
            "divide_by_sample_count": False, "n_components": 6,
            "mode_pca_seed": args.mode_pca_seed,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "display_signs": [1, -1, 1], "matplotlib": matplotlib.__version__,
        }, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
