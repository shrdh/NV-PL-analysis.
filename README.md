# NV-PL-analysis.
Code for analyzing NV-diamond photoluminescence spectra for temperature prediction using PCA, LDA, CNN, MLP, optimized MLP, autoencoder, and expert-derived features.

## Trained Sensor A models

Download the saved CNN, ReLU MLP and optimized MLP models from the [Sensor A trained-model release](https://github.com/shrdh/NV-PL-analysis./releases/tag/sensor-a-models-v1). The model files are release attachments, separate from the code folders. Their learned weights are unchanged.

Experimental data are not included. Use the original prepared CSV, wavelength order, observation selection and training-derived preprocessing. The scripts reconstruct preprocessing from the original training split unless matching saved preprocessing is supplied with `--preprocessing`.

Place the matching model and your prepared CSV in its analysis folder. Run `python -m pip install -r requirements.txt` from that folder, followed by the relevant command:

CNN (folder `sensor-A-CNN`):
```bash
python cnn_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_cnn.keras --make-modes
```

ReLU MLP (folder `sensor-A-ReLU-MLP`):
```bash
python mlp_relu_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_mlp_relu.keras --make-modes
```

Optimized MLP (folder `sensor-A-optimized-MLP`):
```bash
python optimized_mlp_sensor_A.py --data sensor_A_spectra.csv --model sensor_A_optimized_mlp.keras --make-modes
```

Replace the example data filename with your actual path. These commands load the saved networks without retraining. The release includes SHA256 checksums. The seed-8 autoencoder files are available in the separate release below.


## Saved seed-8 autoencoder

Download the network, temperature regressor and scaling file from the [Sensor A seed-8 autoencoder release](https://github.com/shrdh/NV-PL-analysis./releases/tag/sensor-a-autoencoder-seed8-v1). Place the three files together in `saved_sensorA_AE_seed8`.

From `sensor-A-autoencoder`, run:

```bash
python -m pip install -r requirements.txt
python autoencoder_sensor_A.py --data sensor_A_spectra.csv --artifacts saved_sensorA_AE_seed8 --make-modes
```

This loads the saved model without retraining. Temperature prediction uses scaled spectra; mode plotting defaults to the original unscaled-input calculation. The updated script completed an evaluation on the original CSV, giving training RMSE 1.076262 K and testing RMSE 1.076332 K and generating three PNG/PDF mode plots. See the autoencoder folder README for details. Experimental data are not included.
