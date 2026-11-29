"""Quick shape test for the hand-signal CNN.

Run from the repository root:
    python test_model.py
"""

import torch

from models.hand_signal_controller.cnn_1d.model import GestureCNN


def main():
    model = GestureCNN(num_classes=4)
    dummy_input = torch.randn(8, 1, 32)
    output = model(dummy_input)

    print("Input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    assert output.shape == (8, 4)
    print("Model shape test passed.")


if __name__ == "__main__":
    main()
