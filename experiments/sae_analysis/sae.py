"""TopK sparse autoencoder with a fixed input scale s > 0.

For a column vector h in R^d, let x = h / s. The model computes
z = TopK_k(ReLU(W_e (x - b_d) + b_e)), x_hat = W_d z + b_d, and
h_hat = s x_hat. The matrices W_e and W_d have shapes (m, d) and (d, m),
and b_e and b_d are column vectors in R^m and R^d, respectively.
W_d has unit-norm columns. TopK keeps the k largest entries and zeros the
rest. The code z is nonnegative and may have fewer than k nonzero entries.
In tensor batches, rows are samples and these formulas apply to each row
transposed into a column vector.
"""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TopKSAE(nn.Module):
    """Encode normalized image tokens with sparse TopK codes."""

    def __init__(self, d: int, width: int, k: int, scale: float = 1.0):
        super().__init__()
        if not 1 <= k <= width:
            raise ValueError("k must be between 1 and width")
        scale_tensor = torch.tensor(scale, dtype=torch.float32)
        if not torch.isfinite(scale_tensor) or scale_tensor <= 0:
            raise ValueError("scale must be finite and positive")
        self.d, self.width, self.k = d, width, k
        decoder = F.normalize(torch.randn(d, width), dim=0)
        self.W_dec = nn.Parameter(decoder)
        self.W_enc = nn.Parameter(decoder.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(width))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("scale", scale_tensor)

    def pre_activation(self, x: Tensor) -> Tensor:
        """Compute the nonnegative activations before TopK selection."""
        return F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)

    def encode(self, x: Tensor) -> Tensor:
        """Return sparse codes for normalized tokens."""
        pre = self.pre_activation(x)
        values, indices = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, indices, values)

    def decode(self, z: Tensor) -> Tensor:
        """Reconstruct normalized tokens from sparse codes."""
        return z @ self.W_dec.T + self.b_dec

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return normalized reconstructions and sparse codes."""
        z = self.encode(x)
        return self.decode(z), z

    def encode_raw(self, h: Tensor) -> Tensor:
        """Encode tokens in their original units."""
        return self.encode(h / self.scale)

    def decode_raw(self, z: Tensor) -> Tensor:
        """Reconstruct tokens in their original units."""
        return self.decode(z) * self.scale

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Renormalize the decoder columns in place."""
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True))

    @torch.no_grad()
    def remove_parallel_grad_(self) -> None:
        """Remove the decoder gradient parallel to each decoder column."""
        grad = self.W_dec.grad
        if grad is not None:
            grad.sub_((grad * self.W_dec).sum(dim=0, keepdim=True) * self.W_dec)

    def config(self) -> dict:
        """Return the constructor parameters for a checkpoint."""
        return {"d": self.d, "width": self.width, "k": self.k, "scale": self.scale.item()}

    @classmethod
    def from_checkpoint(cls, path: str | Path, map_location="cpu") -> "TopKSAE":
        """Restore a model from a saved checkpoint."""
        checkpoint = torch.load(Path(path), map_location=map_location)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(checkpoint["state_dict"]["scale"].device)


def save_checkpoint(model: TopKSAE, path: str | Path, extra: dict) -> None:
    """Save the model parameters, scale, and run metadata."""
    torch.save({"config": model.config(), "state_dict": model.state_dict(), "extra": extra}, Path(path))


def scale_from_data(h: np.ndarray) -> float:
    """Return the root mean square of the training activation entries."""
    scale = float(np.sqrt(np.square(h, dtype=np.float64).mean()))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("The data scale must be finite and positive")
    return scale
