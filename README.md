# Arduino-Project

A collection of small sensor-based machine-learning experiments built around
an Arduino Uno R3. Models are trained on a computer and, where practical,
converted or adapted for embedded inference on the Uno.

## Projects

1. **Hand-signal computer controller** — HC-SR04 distance sequences classify
   approach, retreat, approach-then-retreat, and idle movements. A Python
   program on the computer can map recognized gestures to media controls.
2. **Smart fan** — proposed DHT11 temperature/humidity classification.
3. **Light pattern reader** — proposed photoresistor pattern classification.
4. **Motion gestures** — proposed joystick (or optional MPU-6050) sequence
   classification.
5. **Sound patterns** — proposed sound-level pattern classification.

The hand-signal controller is the first model being implemented.

## Repository layout

```text
Arduino-Project/
├── models/
│   └── hand_signal_controller/
│       ├── cnn_1d/
│       │   ├── data/
│       │   │   ├── raw/
│       │   │   └── processed/
│       │   ├── checkpoints/
│       │   └── model.py
│       └── mlp/
│           ├── data/
│           └── checkpoints/
├── projects/
│   ├── smart_fan/
│   ├── light_reader/
│   ├── motion_gestures/
│   └── sound_patterns/
├── train.py
└── requirements.txt
```

Each model architecture has its own data and checkpoint directories.
There is one shared training entry point at the repository root.

## Hand-signal controller: first steps

- Sensor: HC-SR04 ultrasonic distance sensor
- Sampling target: 10 Hz (one reading every 100 ms)
- Initial input window: 32 readings (about 3.2 seconds)
- First architecture: PyTorch 1D CNN
- Gesture labels: `approach`, `retreat`, `approach_retreat`, `idle`

The HC-SR04 measures distance, not hand shape. The first model therefore
recognizes distance-motion patterns rather than arbitrary hand poses.

## Setup

Use Python 3.10 or newer, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Training

After collecting labeled CSV recordings, place each recording in its
matching folder under:

```text
models/hand_signal_controller/cnn_1d/data/raw/
```

Each CSV needs a `distance_cm` column. Keep separate recording sessions in
separate files. At least two CSV recordings per gesture class are needed so
the script can split by recording before creating training windows.

Run from the repository root:

```bash
python train.py --model cnn_1d --epochs 50
```

The best validation checkpoint is saved under
`models/hand_signal_controller/cnn_1d/checkpoints/`.

**No trained weights are included yet.** The architecture and training
pipeline are in place, but meaningful training requires real labeled
sensor recordings.
