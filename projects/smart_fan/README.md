# Smart Fan

## Sensor
The DHT11 measures temperature and humidity.

## Goal
Train a small classifier to decide whether the fan should be on or off
from labeled temperature and humidity readings. The labels should reflect
the intended fan decision for each recorded environment.

## Data and learning
Record readings over USB serial, label the examples, and train on the
computer. The Arduino Uno R3 has very limited RAM and flash, so the final
model must be small enough for an embedded implementation.
