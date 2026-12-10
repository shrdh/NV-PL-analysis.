"""Sensor A optimized sigmoid MLP evaluation and original uncentered mode calculation."""

import argparse
import json
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import svd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def select_data(path, row_start, row_stop, excluded_row):
    """Preserve the source script's read-limit, exclusion, then positional slice."""
    df = pd.read_csv(path, nrows=row_stop)
    if len(df) != row_stop or df.shape[1] != 1341:
        raise ValueError("Expected the full input with temperature + 1340 features.")
    if excluded_row not in df.index:
        raise ValueError("The requested excluded row is not in the input range.")
    df = df.drop(index=excluded_row).iloc[row_start:row_stop]
    X = df.iloc[:, 1:].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(df.iloc[:, 0], errors="raise") + 273.15
    if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite spectral values or temperatures; no imputation performed.")
    return X, y


def predict(model, X_scaled, y_scaler, batch_size):
    values = model.predict(X_scaled, batch_size=batch_size, verbose=0)
    return y_scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()


def uncentered_modes(extractor, X_scaled, batch_size):
    """Original uncentered cross-products of final hidden activations and scaled spectra."""
    spectral_mean = X_scaled.mean(axis=0)
    modes = None
    for start in range(0, len(X_scaled), batch_size):
        batch = X_scaled[start:start + batch_size]
        A = np.asarray(extractor(batch.astype(np.float32), training=False), dtype=np.float64)
        part = A.T @ batch
        modes = part if modes is None else modes + part
    if not np.isfinite(modes).all():
        raise ValueError("Nonfinite xMoDs; do not replace invalid values silently.")
    return modes, spectral_mean


def decorrelate_modes(modes):
    """PCA via SVD: center across mode rows, then retain six wavelength directions."""
    centered_modes = modes - modes.mean(axis=0)
    _, singular_values, directions = svd(centered_modes, full_matrices=False)
    energy = singular_values ** 2
    if energy.sum() == 0:
        raise ValueError("Mode matrix has no variation to summarize.")
    return directions[:6], energy[:6] / energy.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--preprocessing", type=Path,
                        help="Trusted pickle containing x_scaler, y_scaler, feature_columns.")
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_optimized_mlp"))
    parser.add_argument("--row-start", type=int, default=10000)
    parser.add_argument("--row-stop", type=int, default=190000)
    parser.add_argument("--exclude-row", type=int, default=111097)
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Evaluation batch size, not an asserted training setting.")
    parser.add_argument("--make-modes", action="store_true")
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if not 0 <= args.row_start < args.row_stop or args.batch_size < 1 or args.dpi < 1:
        parser.error("Invalid row bounds, batch size or DPI.")

    import tensorflow as tf
    import keras


    X, y = select_data(args.data, args.row_start, args.row_stop, args.exclude_row)
    wavelengths = X.columns.to_numpy(dtype=float)
    if not np.isfinite(wavelengths).all():
        raise ValueError("Wavelength headers must be finite numeric values in nm.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )


    if args.preprocessing:
        with args.preprocessing.open("rb") as stream:
            saved = pickle.load(stream)
        if list(saved["feature_columns"]) != X.columns.tolist():
            raise ValueError("Wavelength headers/order differ from saved preprocessing.")
        x_scaler, y_scaler = saved["x_scaler"], saved["y_scaler"]
    else:
        x_scaler = MinMaxScaler().fit(X_train)
        y_scaler = MinMaxScaler().fit(y_train.to_numpy().reshape(-1, 1))
    if tuple(x_scaler.feature_range) != (0, 1) or tuple(y_scaler.feature_range) != (0, 1):
        raise ValueError("The supplied model expects [0, 1] min-max scaling.")
    X_train_scaled = x_scaler.transform(X_train)
    X_test_scaled = x_scaler.transform(X_test)
    if not np.isfinite(X_train_scaled).all() or not np.isfinite(X_test_scaled).all():
        raise ValueError("Scaled spectra must be finite.")


    model = tf.keras.models.load_model(args.model, compile=False)
    dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
    if (tuple(model.input_shape[1:]) != (1340,) or tuple(model.output_shape[1:]) != (1,)
            or model.count_params() != 2020654
            or [layer.units for layer in dense_layers] != [1000, 500, 250, 150, 75, 64, 1]
            or [layer.get_config()["activation"] for layer in dense_layers] != ["sigmoid"] * 6 + ["linear"]):
        raise ValueError("Saved model does not match the verified Sensor A optimized MLP.")
    args.output.mkdir(parents=True, exist_ok=True)


    metrics = {}
    for label, scaled, target in [("train", X_train_scaled, y_train),
                                  ("test", X_test_scaled, y_test)]:
        predicted = predict(model, scaled, y_scaler, args.batch_size)
        metrics[f"{label}_rmse_K"] = float(np.sqrt(mean_squared_error(target, predicted)))
        pd.DataFrame({"source_row_index": target.index,
                      "actual_temperature_K": target.to_numpy(),
                      "predicted_temperature_K": predicted}).to_csv(
            args.output / f"{label}_predictions.csv", index=False)
        print(f"{label.capitalize()} RMSE: {metrics[f'{label}_rmse_K']:.6f} K", flush=True)

    with (args.output / "sensor_A_optimized_mlp_preprocessing.pkl").open("wb") as stream:
        pickle.dump({"x_scaler": x_scaler, "y_scaler": y_scaler,
                     "feature_columns": X.columns.tolist()}, stream)
    (args.output / "model_architecture.json").write_text(model.to_json())
    settings = {
        "sensor": "A", "data_filename": args.data.name, "model_filename": args.model.name,
        "row_start": args.row_start, "read_limit_and_row_stop": args.row_stop,
        "excluded_original_row": args.exclude_row,
        "selection_order": "read limit, exclude original row, then positional slice",
        "split_seed": 42, "test_fraction": 0.2,
        "n_train": len(X_train), "n_test": len(X_test),
        "preprocessing_source": "saved scalers" if args.preprocessing else "fit on recreated training split",
        "metrics": metrics,
        "software": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "keras": keras.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "scipy": scipy.__version__},
    }
    (args.output / "evaluation.json").write_text(json.dumps(settings, indent=2))


    if args.make_modes:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        extractor = tf.keras.Model(model.inputs[0], dense_layers[-2].output)
        modes, spectral_mean = uncentered_modes(extractor, X_train_scaled, args.batch_size)

        directions, explained = decorrelate_modes(modes)
        displayed = directions[:3].copy()
        displayed[1] *= -1
        np.save(args.output / "uncentered_modes.npy", modes)
        np.save(args.output / "training_scaled_spectral_mean.npy", spectral_mean)
        np.save(args.output / "decorrelated_modes.npy", directions)
        np.save(args.output / "displayed_modes.npy", displayed)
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
                fig.savefig(args.output / f"OptimumMLP_de_correlated_mode_{i+1}.{ext}", dpi=args.dpi)
            plt.close(fig)
        (args.output / "mode_settings.json").write_text(json.dumps({
            "layer": dense_layers[-2].name, "hidden_units": 64,
            "spectral_basis": "min-max-scaled training spectra, without mean subtraction",
            "formula": "activations.T @ scaled_spectra",
            "divide_by_sample_count": False, "mode_shape": list(modes.shape),
            "decorrelation": "center mode rows, then scipy.linalg.svd",
            "n_components": 6, "explained_variance_ratio": explained.tolist(),
            "display_signs": [1, -1, 1], "matplotlib": matplotlib.__version__,
        }, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
