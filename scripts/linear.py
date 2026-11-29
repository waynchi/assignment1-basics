import torch

from einops import rearrange, einsum


class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype

        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features))

        std_dev = (2 / (in_features + out_features)) ** 0.5
        torch.nn.init.trunc_normal_(self.weight, 0, std_dev, -3 * std_dev, 3 * std_dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # return Wx
        return einsum(
            self.weight,
            x,
            "out_dim in_dim, ... in_dim -> ... out_dim",
        )
