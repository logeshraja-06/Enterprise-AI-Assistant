"""
Experiment 05: Neural Network Weights and Biases

Concept:
A Linear layer `y = x @ W.T + b` transforms an input vector `x` using learned weights `W`
and additive bias `b`. Parameters are frozen during inference (`requires_grad=False`).

Why Needed:
Every Transformer attention projection (Q, K, V, Out) and feed-forward block is a stack of Linear layers.

Common Mistakes:
- Confusing parameter count formula: Linear(in_features, out_features) has `in*out + out` parameters.
"""

import torch
import torch.nn as nn


def main() -> None:
    print("=== Experiment 05: Neural Network Weights & Biases ===")
    torch.manual_seed(42)
    layer = nn.Linear(in_features=4, out_features=3)
    print(f"Weight W shape: {tuple(layer.weight.shape)} -> {layer.weight.numel()} params")
    print(f"Bias b shape:   {tuple(layer.bias.shape)} -> {layer.bias.numel()} params")
    print(f"Total parameters: {sum(p.numel() for p in layer.parameters())} (4*3 + 3 = 15)")

    x = torch.tensor([[1.0, 2.0, -1.0, 0.5]])
    with torch.inference_mode():
        y_nn = layer(x)
        y_manual = x @ layer.weight.T + layer.bias

    print(f"nn.Linear output: {y_nn.tolist()}")
    print(f"Manual W*x+b out: {y_manual.tolist()}")
    print(f"Max diff: {float(torch.max(torch.abs(y_nn - y_manual)).item()):.2e}")


if __name__ == "__main__":
    main()

