"""Evaluate the saved Sensor A CNN and optionally reproduce its mode plots.

No model training is performed. See README.md for the paper-to-code mapping.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def standardize(frame, mean, std):
    """Apply training-only wavelength-wise z-score normalization."""
    values = (frame.to_numpy(dtype=np.float64) - mean) / std
    if not np.isfinite(values).all():
        raise ValueError("Input spectra or standardized values are not finite.")
    return values


def predict_batches(model, frame, mean, std, batch_size):
    result = []
    for start in range(0, len(frame), batch_size):
        values = standardize(frame.iloc[start:start + batch_size], mean, std)
        inputs = values.astype(np.float32)[..., None]
        result.append(np.asarray(model(inputs, training=False)).reshape(-1))
    return np.concatenate(result)


def construct_modes(extractor, frame, mean, std, batch_size):
    """Sum A_batch.T @ X_batch; equivalent to the original full-data product.

    A: Flatten activations. X: standardized training spectra. Do not divide by
    sample count or use unstandardized spectra: neither was done in the source.
    Batching avoids storing all 144000 x 41472 activations at once.
    """
    modes = None
    for start in range(0, len(frame), batch_size):
        values = standardize(frame.iloc[start:start + batch_size], mean, std)
        activations = np.asarray(
            extractor(values.astype(np.float32)[..., None], training=False)
        )
        if activations.ndim != 2:
            raise ValueError("The selected layer must return flat feature vectors.")
        contribution = activations.astype(np.float64).T @ values
        if modes is None:
            modes = contribution
        else:
            modes += contribution
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--preprocessing", type=Path,
                        help="Optional original training mean/std/feature_columns NPZ.")
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_cnn"))
    parser.add_argument("--row-start", type=int, default=10000)
    parser.add_argument("--row-stop", type=int, default=190000)
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Prediction/analysis batch size, not a training setting.")
    parser.add_argument("--evaluate-train", action="store_true")
    parser.add_argument("--make-modes", action="store_true")
    parser.add_argument("--mode-pca-seed", type=int, default=None,
                        help="Original mode PCA seed was unset; optional for new runs.")
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if not 0 <= args.row_start < args.row_stop:
        parser.error("Require 0 <= row-start < row-stop (exclusive).")
    if args.batch_size < 1 or args.dpi < 1:
        parser.error("Batch size and DPI must be positive.")

    import tensorflow as tf
    import keras

    # 1. Section 3.1: prepared spectra and temperatures; retain original rows.
    df = pd.read_csv(args.data)
    if len(df) < args.row_stop or df.shape[1] != 1341:
        raise ValueError("Expected enough rows and temperature + 1340 spectral columns.")
    selected = df.iloc[args.row_start:args.row_stop]
    X = selected.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(selected.iloc[:, 0], errors="raise") + 273.15
    wavelengths = X.columns.to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(wavelengths).all():
        raise ValueError("Temperatures and wavelength headers must be finite.")

    # 2. Recreate the original spectrum-level 80:20 split, seed 42.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )

    # 3. Section 3.1: normalize each wavelength using TRAINING statistics only.
    # The original source uses np.std(..., axis=0), i.e. ddof=0.
    if args.preprocessing:
        with np.load(args.preprocessing, allow_pickle=False) as saved:
            if saved["feature_columns"].tolist() != X.columns.tolist():
                raise ValueError("Wavelength headers/order differ from saved preprocessing.")
            mean = np.asarray(saved["mean"], dtype=np.float64)
            std = np.asarray(saved["std"], dtype=np.float64)
        preprocessing_source = "supplied saved training statistics"
    else:
        mean = np.asarray(np.mean(X_train, axis=0), dtype=np.float64)
        std = np.asarray(np.std(X_train, axis=0, ddof=0), dtype=np.float64)
        preprocessing_source = "reconstructed from original training split"
    if mean.shape != (1340,) or std.shape != (1340,):
        raise ValueError("Expected one mean and standard deviation per wavelength.")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid training statistics or zero-variance wavelength.")

    # 4. Sections 3.5/3.5.1 and Figure 7(b): load trained CNN, never refit it.
    model = tf.keras.models.load_model(args.model, compile=False)
    if tuple(model.input_shape[1:]) != (1340, 1) or tuple(model.output_shape[1:]) != (1,):
        raise ValueError("Expected saved CNN input (1340, 1) and scalar output.")
    if model.count_params() != 57508890:
        raise ValueError("Parameter count differs from the supplied Sensor A CNN.")
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "sensor_A_cnn_preprocessing.npz",
             mean=mean, std=std, feature_columns=np.asarray(X.columns, dtype=str))

    # 5. Table 1: held-out RMSE in Kelvin; the output is already in Kelvin.
    results = {}
    subsets = [("test", X_test, y_test)]
    if args.evaluate_train:
        subsets.append(("train", X_train, y_train))
    for name, frame, temperatures in subsets:
        predictions = predict_batches(model, frame, mean, std, args.batch_size)
        rmse = float(np.sqrt(mean_squared_error(temperatures, predictions)))
        results[f"{name}_rmse_K"] = rmse
        pd.DataFrame({
            "source_row_index": temperatures.index,
            "actual_temperature_K": temperatures.to_numpy(),
            "predicted_temperature_K": predictions,
        }).to_csv(args.output / f"{name}_predictions.csv", index=False)
        print(f"{name.capitalize()} RMSE: {rmse:.6f} K", flush=True)

    metadata = {
        "sensor": "A", "model_parameters": model.count_params(),
        "data_filename": args.data.name, "data_sha256": sha256(args.data),
        "model_filename": args.model.name, "model_sha256": sha256(args.model),
        "row_start": args.row_start, "row_stop_exclusive": args.row_stop,
        "test_fraction": 0.2, "split_seed": 42, "std_ddof": 0,
        "n_train": len(X_train), "n_test": len(X_test),
        "preprocessing_source": preprocessing_source,
        "temperature_unit": "Kelvin", "results": results,
        "software": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "keras": keras.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (args.output / "model_architecture.json").write_text(model.to_json())
    (args.output / "evaluation.json").write_text(json.dumps(metadata, indent=2))

    # 6. Figure 3: reproduce the author's FLATTEN-layer mode construction.
    # This is not the final hidden Dense layer or scalar output layer.
    if args.make_modes:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        flatten_indices = [i for i, layer in enumerate(model.layers)
                           if isinstance(layer, tf.keras.layers.Flatten)]
        if len(flatten_indices) != 1:
            raise ValueError("Expected exactly one Flatten layer; no automatic substitution.")
        inputs = tf.keras.Input(shape=(1340, 1))
        activation = inputs
        for layer in model.layers[:flatten_indices[0] + 1]:
            activation = layer(activation)
        extractor = tf.keras.Model(inputs, activation)
        print("Constructing Flatten-layer modes; this can take substantial time.", flush=True)
        modes = construct_modes(extractor, X_train, mean, std, args.batch_size)
        # Rows = Flatten features, columns = wavelengths. PCA centers across rows.
        pca = PCA(n_components=6, random_state=args.mode_pca_seed)
        pca.fit(modes)
        np.save(args.output / "cnn_constructed_modes.npy", modes)
        np.save(args.output / "cnn_decorrelated_modes.npy", pca.components_)
        np.save(args.output / "wavelengths_nm.npy", wavelengths)
        displayed = pca.components_[:3].copy()
        displayed[0] *= -1  # Original display-only sign convention.
        np.save(args.output / "cnn_displayed_modes.npy", displayed)
        for i, mode in enumerate(displayed):
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(wavelengths, mode)
            ax.set_xlabel("Wavelength (nm)", fontsize=16)
            ax.set_ylabel("Significance (au)", fontsize=16)
            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=14)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(args.output / f"CNN_de_correlated_mode_{i+1}.{ext}", dpi=args.dpi)
            plt.close(fig)
        details = {
            "feature_layer": model.layers[flatten_indices[0]].name,
            "constructed_modes_shape": list(modes.shape),
            "spectral_basis": "training-standardized spectra",
            "formula": "Flatten_activations.T @ standardized_training_spectra",
            "divide_by_sample_count": False, "pca_components": 6,
            "pca_random_state": args.mode_pca_seed,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "displayed_components": [1, 2, 3], "display_signs": [-1, 1, 1],
            "matplotlib_version": matplotlib.__version__,
        }
        (args.output / "mode_settings.json").write_text(json.dumps(details, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
