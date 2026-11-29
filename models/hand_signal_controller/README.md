# Hand-Signal Controller

This project uses an HC-SR04 ultrasonic sensor to measure hand distance.
The first model is a small PyTorch 1D CNN that classifies short sequences
of distance measurements.

## Initial gesture classes

| Folder / label | Meaning |
| --- | --- |
| `approach` | Hand moves closer to the sensor |
| `retreat` | Hand moves farther from the sensor |
| `approach_retreat` | Hand moves closer and then farther away |
| `idle` | Hand remains relatively still |

The HC-SR04 measures distance, not hand shape. These are distance-motion
classes, not arbitrary hand poses such as an open palm or a fist.

## Sensor and model settings

- Sampling rate: 10 readings per second (100 ms interval)
- Sequence length: 32 readings (about 3.2 seconds)
- Input tensor: `(batch_size, 1, 32)`
- Output: four raw class scores (logits)
- Architecture: 1D CNN
- Training framework: PyTorch on the computer, not on the Uno R3

## Dataset layout

Place CSV recordings in the matching class folder:

```text
cnn_1d/data/raw/
├── approach/
├── retreat/
├── approach_retreat/
└── idle/
```

Each CSV must contain a `distance_cm` column. A `timestamp_ms` column
may also be included. Invalid readings (zero, negative, or above 400 cm)
are ignored by the training loader.

Keep separate recording sessions in separate CSV files. The training
script splits by recording file before making windows, so windows from
one recording cannot appear in both training and validation sets.
At least two CSV recordings per class are required.

## Train

From the repository root:

```bash
python -m pip install -r requirements.txt
python train.py --model cnn_1d --epochs 50
```

The best validation checkpoint is written to
`models/hand_signal_controller/cnn_1d/checkpoints/best_model.pt`.

A trained checkpoint cannot be produced until real labeled sensor
recordings have been collected.
