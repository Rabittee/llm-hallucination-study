"""Reconstructed DPO objective for one preference pair, using log probabilities."""
from math import exp, log1p


def loss_and_grad(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """Return loss and derivatives w.r.t. both policy log probabilities.

    Sum token log probabilities over each answer including EOS, masking the prompt.
    The reference log probabilities are constants. Average over pairs before
    propagating these derivatives through the model.
    """
    margin = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    loss = max(0.0, -margin) + log1p(exp(-abs(margin)))
    grad = -beta * exp(-max(0.0, margin)) / (1.0 + exp(-abs(margin)))
    return loss, grad, -grad


if __name__ == "__main__":
    # Illustrative log probabilities, not measured model outputs.
    for rejected in (-4, -8, -16):
        loss, pos, neg = loss_and_grad(-3, rejected, -3, -4)
        print(f"chosen=-3  rejected={rejected:3d}  loss={loss:.4f}  gradients=({pos:.4f}, {neg:.4f})")
