"""
Experiment 07: Next-Token Prediction Simulation (Conceptual Educational Simulation)

Concept:
An autoregressive decoder appends each newly sampled token back onto the input sequence and runs
the forward pass again until generating an End-Of-Sequence (EOS) token or hitting `max_tokens`.
NOTE: Pure conceptual Python simulation — does not expose internal Ollama hidden states.
"""


def main() -> None:
    print("=== Experiment 07: Next-Token Prediction (Conceptual Simulation) ===")
    transitions = {
        ("Local",): "models",
        ("Local", "models"): "preserve",
        ("Local", "models", "preserve"): "data",
        ("Local", "models", "preserve", "data"): "privacy.",
        ("Local", "models", "preserve", "data", "privacy."): "<EOS>",
    }
    seq = ["Local"]
    for step in range(1, 7):
        nxt = transitions.get(tuple(seq), "<EOS>")
        print(f"Step {step}: context={' '.join(seq)!r} -> predicted={nxt!r}")
        if nxt == "<EOS>":
            break
        seq.append(nxt)


if __name__ == "__main__":
    main()

