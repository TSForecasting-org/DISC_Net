import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_pred(output):
    if isinstance(output, dict): return output["pred"]
    if isinstance(output, (tuple, list)): return output[0]
    return output


class RegimeAdaptiveMultiGranularityModel(nn.Module):
    def __init__(self, fine_model, coarse_model, target_idx, coarse_kernel=5, local_window=7,
                 gate_hidden=16, consistency_eta=1.0, initial_coarse_weight=0.05):
        super().__init__()
        if coarse_kernel < 2: raise ValueError("coarse_kernel must be at least 2.")
        if not 0 < initial_coarse_weight < 1: raise ValueError("initial_coarse_weight must be in the interval (0, 1).")

        self.fine_model = fine_model
        self.coarse_model = coarse_model
        self.target_idx = int(target_idx)
        self.coarse_kernel = int(coarse_kernel)
        self.local_window = int(local_window)
        self.consistency_eta = float(consistency_eta)

        self.gate = nn.Sequential(nn.Linear(4, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        bias = math.log(initial_coarse_weight / (1.0 - initial_coarse_weight))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, bias)

    def build_coarse_input(self, x):
        if x.ndim != 3: raise ValueError(f"Input must have shape [B, L, C], now the shape={tuple(x.shape)}")
        seq_len = x.shape[1]
        coarse = F.avg_pool1d(x.transpose(1, 2), kernel_size=self.coarse_kernel,
                              stride=self.coarse_kernel, ceil_mode=True)
        coarse = F.interpolate(coarse, size=seq_len, mode="linear", align_corners=False)
        return coarse.transpose(1, 2)

    def calculate_scale_deviation(self, x):
        if not 0 <= self.target_idx < x.shape[-1]:
            raise ValueError(f"target_idx={self.target_idx} is out of the input feature range.")

        window = min(self.local_window, x.shape[1])
        history = x[:, -window:, self.target_idx]
        last_value = history[:, -1]
        local_mean = history.mean(dim=1)
        local_std = history.std(dim=1, unbiased=False).clamp_min(1e-6)
        return (last_value - local_mean).abs() / local_std

    def forward(self, x):
        coarse_x = self.build_coarse_input(x)
        fine_pred = extract_pred(self.fine_model(x))
        coarse_pred = extract_pred(self.coarse_model(coarse_x))

        if fine_pred.shape != coarse_pred.shape:
            raise ValueError(f"Branch output shapes do not match. fine={tuple(fine_pred.shape)}, coarse={tuple(coarse_pred.shape)}")

        batch_size = fine_pred.shape[0]
        fine_summary = fine_pred.reshape(batch_size, -1).mean(dim=1)
        coarse_summary = coarse_pred.reshape(batch_size, -1).mean(dim=1)
        pred_diff = (fine_pred - coarse_pred).abs().reshape(batch_size, -1).mean(dim=1)
        scale_deviation = self.calculate_scale_deviation(x)

        gate_input = torch.stack([fine_summary, coarse_summary, pred_diff, scale_deviation], dim=-1)
        coarse_weight = torch.sigmoid(self.gate(gate_input))
        weight_shape = [batch_size] + [1] * (fine_pred.ndim - 1)
        pred = fine_pred + coarse_weight.view(*weight_shape) * (coarse_pred - fine_pred)

        consistency_weight = torch.exp(-self.consistency_eta * scale_deviation).detach()

        return {
            "pred": pred,
            "fine_pred": fine_pred,
            "coarse_pred": coarse_pred,
            "coarse_weight": coarse_weight,
            "scale_deviation": scale_deviation,
            "consistency_weight": consistency_weight,
        }