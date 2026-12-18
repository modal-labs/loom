"""Three-stream residuals with frozen per-stream gains."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Readout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.read_logit = nn.Parameter(torch.zeros(3), requires_grad=False)

    def forward(self, streams: Tensor) -> Tensor:
        if streams.is_cuda and not self.read_logit.requires_grad:
            from loom.kernels.residual.three_stream import Read

            return Read.apply(streams, self.read_logit)
        weights = self.read_logit.float().sigmoid().to(streams.dtype)
        return (streams.float() * weights[:, None]).sum(-2).to(streams.dtype)


class Connection(Readout):
    def __init__(self) -> None:
        super().__init__()
        self.write_logit = nn.Parameter(torch.zeros(3), requires_grad=False)
        self.retention_logit = nn.Parameter(torch.zeros(3), requires_grad=False)

    def write(
        self, streams: Tensor, update: Tensor, extra: Tensor | None = None
    ) -> Tensor:
        if streams.is_cuda and not (
            self.write_logit.requires_grad or self.retention_logit.requires_grad
        ):
            from loom.kernels.residual.three_stream import Write

            return Write.apply(
                streams, update, self.write_logit, self.retention_logit, extra
            )
        if extra is not None:
            update = update.float() + extra.float()
        retention = 1 - 0.1 * (-self.retention_logit.float()).sigmoid()
        write = 2 * self.write_logit.float().sigmoid()
        return torch.addcmul(
            streams.float() * retention[:, None],
            update.float().unsqueeze(-2),
            write[:, None],
        ).to(streams.dtype)
