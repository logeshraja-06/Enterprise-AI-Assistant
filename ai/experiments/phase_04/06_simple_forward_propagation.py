"""
Experiment 06: Simple Forward Propagation

Concept:
Forward propagation passes input through Linear -> Non-linear Activation (GELU/ReLU) -> Linear layers
to transform raw representations into higher-level features without updating weights.

Why Needed:
Shows the difference between training (tracks gradients + updates weights) and inference (`eval()` + `inference_mode()`).

Common Mistakes:
- Forgetting `model.eval()`, leaving Dropout active and making embeddings non-deterministic.
- Keeping gradients enabled during inference, wasting VRAM.
"""

import torch
import torch.nn as nn


class TinyEncoder(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 8, out_dim: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    print("=== Experiment 06: Simple Forward Propagation ===")
    torch.manual_seed(7)
    model = TinyEncoder()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    x = torch.tensor([[0.5, -1.0, 2.0, 0.25], [0.1, 0.2, 0.3, 0.4]])
    with torch.inference_mode():
        out1 = model(x)
        out2 = model(x)

    print(f"Input shape:  {tuple(x.shape)}")
    print(f"Output shape: {tuple(out1.shape)}")
    print(f"Deterministic in eval(): {torch.allclose(out1, out2)}")
    print(f"Requires grad on output: {out1.requires_grad}")


if __name__ == "__main__":
    main()

