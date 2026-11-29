# Motion Gestures

## Sensor
This project currently proposes using the joystick module, which provides
X and Y potentiometer readings plus a push button. An MPU-6050 can be
considered later if that module is available.

## Goal
Classify movements such as up, down, left, right, and a circle from
sequences of sensor readings.

## Data and learning
Record multiple labeled examples, starting from a consistent centered
position. Train on the computer and test on separate recordings.
