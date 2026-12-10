"""Evaluate the saved Sensor A seed-8 autoencoder, or explicitly train a new model."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import register_keras_serializable
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

@register_keras_serializable()
class Autoencoder(Model):

    def __init__(self, input_shape=(1340,), latent_dim=5, **kwargs):
        super().__init__(**kwargs)
        self.input_shape_value = tuple(input_shape)
        self.latent_dim_value = int(latent_dim)

        self.encoder = self.build_encoder(
            input_shape,
            latent_dim
        )

        self.decoder = self.build_decoder(
            input_shape,
            latent_dim
        )


    def build_encoder(self, input_shape, latent_dim):

        inputs = layers.Input(
            shape=input_shape
        )

        x = layers.Flatten()(inputs)

        x = layers.Dense(
            1350,
            activation="relu"
        )(x)

        x = layers.Dense(
            650,
            activation="relu"
        )(x)

        x = layers.Dense(
            350,
            activation="relu"
        )(x)

        x = layers.Dense(
            175,
            activation="relu"
        )(x)

        x = layers.Dense(
            56,
            activation="relu"
        )(x)

        x = layers.Dense(
            20,
            activation="relu"
        )(x)


        encoded = layers.Dense(
            latent_dim
        )(x)

        return Model(
            inputs,
            encoded,
            name="encoder"
        )


    def build_decoder(self, input_shape, latent_dim):

        encoded_inputs = layers.Input(
            shape=(latent_dim,)
        )

        x = layers.Dense(
            20,
            activation="relu"
        )(encoded_inputs)

        x = layers.Dense(
            56,
            activation="relu"
        )(x)

        x = layers.Dense(
            175,
            activation="relu"
        )(x)

        x = layers.Dense(
            350,
            activation="relu"
        )(x)

        x = layers.Dense(
            650,
            activation="relu"
        )(x)

        x = layers.Dense(
            1350,
            activation="relu"
        )(x)


        x = layers.Dense(
            int(np.prod(input_shape))
        )(x)

        decoded = layers.Reshape(
            input_shape
        )(x)

        return Model(
            encoded_inputs,
            decoded,
            name="decoder"
        )


    def call(self, inputs):

        encoded = self.encoder(inputs)

        decoded = self.decoder(encoded)

        return decoded


    def get_config(self):
        config = super().get_config()
        config.update(input_shape=self.input_shape_value, latent_dim=self.latent_dim_value)
        return config


def plot_modes(autoencoder, inputs, headers, output, input_basis, dpi=1200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    spectra = np.asarray(inputs[:1000], dtype=np.float64)
    latent = np.asarray(autoencoder.encoder.predict(spectra, batch_size=256, verbose=0), dtype=float)
    xc = spectra - spectra.mean(axis=0)
    zc = latent - latent.mean(axis=0)
    denominator = np.sqrt(np.sum(xc * xc, axis=0)[:, None] * np.sum(zc * zc, axis=0)[None, :])
    correlations = np.divide(xc.T @ zc, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    pca = PCA(n_components=3).fit(correlations.T)
    modes = pca.components_
    displayed = modes.copy()
    displayed[0] *= -1
    wavelengths = np.asarray(headers, dtype=float)
    np.save(output / "Auto_correlation_profiles.npy", correlations)
    np.save(output / "Auto_de_correlated_modes.npy", modes)
    np.save(output / "Auto_displayed_modes.npy", displayed)
    np.save(output / "Auto_wavelengths.npy", wavelengths)
    for i, mode in enumerate(displayed):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(wavelengths, mode)
        ax.set_xlabel("Wavelength (nm)", fontsize=16)
        ax.set_ylabel("Significance (au)", fontsize=16)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=14)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(output / f"Auto_de_correlated_mode_{i+1}.{ext}", dpi=dpi)
        plt.close(fig)
    (output / "mode_settings.json").write_text(json.dumps({
        "input_basis": input_basis, "sample_count": len(spectra),
        "construction": "Pearson correlations, then PCA across five latent profiles",
        "zero_variance_correlations": 0, "display_signs": [-1, 1, 1]
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/sensor_A_autoencoder"))
    parser.add_argument("--mode", choices=["train", "evaluate"], default="evaluate")
    parser.add_argument("--artifacts", type=Path,
                        help="Folder containing the three original seed-8 model/regression/scaling files.")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--make-modes", action="store_true")
    parser.add_argument("--plot-input", choices=["scaled", "unscaled"], default="unscaled",
                        help="Original mode figures use unscaled spectra; scaled is an alternative analysis.")
    parser.add_argument("--dpi", type=int, default=1200)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.dpi < 1:
        parser.error("Epochs, batch size and DPI must be positive.")
    if args.mode == "train" and args.artifacts:
        parser.error("--artifacts is for saved-model evaluation; omit it when training.")
    if args.artifacts:
        model_path = args.artifacts / "sensorA_autoencoder_seed8.keras"
        regressor_path = args.artifacts / "sensorA_AE_regressor_seed8.pkl"
        scaling_path = args.artifacts / "sensorA_AE_scaling_seed8.pkl"
    else:
        model_path = args.output / "autoencoder_sensor_A.keras"
        regressor_path = args.output / "temperature_regressor.pkl"
        scaling_path = args.output / "preprocessing.npz"
    if args.mode == "evaluate":
        for path in (model_path, regressor_path, scaling_path):
            if not path.is_file():
                parser.error(f"Missing saved artifact: {path}. Download the seed-8 files and use --artifacts FOLDER.")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed)

    df = pd.read_csv(args.data, nrows=190000)
    if df.shape[1] != 1341 or len(df) < 190000:
        raise ValueError("Expected full CSV with >=190000 rows and 1340 spectral features.")
    selected = df.iloc[10000:190000]
    X = selected.iloc[:, 1:].to_numpy(dtype=np.float32)
    y = (selected.iloc[:, 0] + 273.15).to_numpy(dtype=np.float32)
    headers = np.asarray(selected.columns[1:], dtype=str)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Spectra and targets must be finite.")
    X_train, X_test, y_train, y_test, index_train, index_test = train_test_split(
        X, y, selected.index.to_numpy(), test_size=0.20, shuffle=True, random_state=42
    )
    args.output.mkdir(parents=True, exist_ok=True)
    history_values = None


    if args.mode == "train":
        if any(p.exists() for p in (model_path, regressor_path, scaling_path)):
            raise FileExistsError("Choose a new output folder to preserve existing trained artifacts.")
        train_min, train_max = np.min(X_train), np.max(X_train)
    elif args.artifacts:
        with scaling_path.open("rb") as handle:
            scaling = pickle.load(handle)
        train_min, train_max = scaling["train_min"], scaling["train_max"]
    else:
        with np.load(scaling_path, allow_pickle=False) as scaling:
            train_min, train_max = scaling["train_min"].item(), scaling["train_max"].item()
            if not np.array_equal(headers, scaling["feature_columns"]):
                raise ValueError("Wavelength columns/order differ from saved preprocessing.")
    if not np.isfinite([train_min, train_max]).all() or train_max <= train_min:
        raise ValueError("Invalid global training range.")
    X_train_scaled = ((X_train - train_min) / (train_max - train_min)).astype(np.float32)
    X_test_scaled = ((X_test - train_min) / (train_max - train_min)).astype(np.float32)

    if args.mode == "train":

        autoencoder = Autoencoder(input_shape=(1340,), latent_dim=5)
        autoencoder(X_train_scaled[:1])
        autoencoder.compile(optimizer=Adam(learning_rate=1e-4), loss="mse")

        history = autoencoder.fit(
            X_train_scaled, X_train_scaled, epochs=args.epochs,
            batch_size=args.batch_size, validation_split=0.10, shuffle=True, verbose=1
        )
        history_values = history.history

    else:
        autoencoder = tf.keras.models.load_model(
            model_path, custom_objects={"Autoencoder": Autoencoder}, compile=False
        )

    encoded_train = autoencoder.encoder.predict(X_train_scaled, batch_size=args.batch_size, verbose=0)
    encoded_test = autoencoder.encoder.predict(X_test_scaled, batch_size=args.batch_size, verbose=0)
    if encoded_train.shape[1] != 5:
        raise ValueError("The paper's autoencoder has five latent variables.")
    if args.mode == "train":

        regressor = LinearRegression().fit(encoded_train, y_train)
        autoencoder.save(model_path)
        with regressor_path.open("wb") as handle:
            pickle.dump(regressor, handle)
        np.savez(scaling_path, train_min=train_min, train_max=train_max, feature_columns=headers)
        (args.output / "training_settings.json").write_text(json.dumps({
            "seed": args.seed, "split_seed": 42, "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": 1e-4,
            "validation_split": 0.10, "loss": "mse", "latent_dim": 5,
            "checkpoint_rule": "final epoch", "row_slice": [10000, 190000],
            "best_validation_epoch": int(np.argmin(history_values["val_loss"]) + 1),
        }, indent=2))
        (args.output / "training_history.json").write_text(json.dumps(history_values, indent=2))
    else:

        with regressor_path.open("rb") as handle:
            regressor = pickle.load(handle)

    metrics = {}
    for name, latent, target, indices in [
        ("train", encoded_train, y_train, index_train),
        ("test", encoded_test, y_test, index_test),
    ]:
        predicted = regressor.predict(latent)
        metrics[name + "_rmse_K"] = float(np.sqrt(mean_squared_error(target, predicted)))
        print(f"{name.capitalize()} RMSE: {metrics[name + '_rmse_K']:.6f} K")
        pd.DataFrame({"source_row_index": indices, "temperature_K": target,
                      "prediction_K": predicted}).to_csv(args.output / f"{name}_predictions.csv", index=False)
    (args.output / "evaluation.json").write_text(json.dumps(metrics, indent=2))
    (args.output / "evaluation_settings.json").write_text(json.dumps({
        "mode": args.mode, "split_seed": 42,
        "model_filename": model_path.name, "regressor_filename": regressor_path.name,
        "scaling_filename": scaling_path.name, "n_train": len(X_train), "n_test": len(X_test),
        "temperature_prediction_input": "global training min-max scaled spectra",
        "plot_input": args.plot_input if args.make_modes else None,
        "published_model_seed": 8 if args.artifacts else None,
        "training_seed": args.seed if args.mode == "train" else None,
    }, indent=2))
    if args.make_modes:
        if args.plot_input == "unscaled":
            plotting_inputs = selected.loc[index_train[:1000]].iloc[:, 1:].to_numpy(dtype=np.float64)
        else:
            plotting_inputs = X_train_scaled[:1000]
        plot_modes(autoencoder, plotting_inputs, headers, args.output, args.plot_input, args.dpi)
    print(f"Saved outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
