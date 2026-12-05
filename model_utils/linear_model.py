import torch
import torch.nn as nn
import torch.nn.functional as F

from model_utils.multigranularity_model import RegimeAdaptiveMultiGranularityModel


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        left = (self.kernel_size - 1) // 2
        right = self.kernel_size - 1 - left
        x = F.pad(x.permute(0, 2, 1), (left, right), mode="replicate")
        return self.avg(x).permute(0, 2, 1)


class CycleTrendLinearModel(nn.Module):
    def __init__(self, seq_len, pred_len, feature_dim, target_idx=0, moving_avg=25, cycle_len=24, eps=1e-5):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.target_idx, self.cycle_len, self.eps = target_idx, cycle_len, eps
        self.gamma = nn.Parameter(torch.ones(1, 1, feature_dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, feature_dim))
        self.moving_avg = MovingAverage(moving_avg)
        self.cycle_pattern = nn.Parameter(torch.zeros(cycle_len, feature_dim))
        self.linear_residual = nn.Linear(seq_len * feature_dim, pred_len)
        self.linear_trend = nn.Linear(seq_len * feature_dim, pred_len)

    def _get_cycle_component(self, length, start_pos, device):
        idx = (torch.arange(length, device=device) + start_pos) % self.cycle_len
        return self.cycle_pattern[idx]

    def forward(self, x):
        batch_size, device = x.size(0), x.device
        mu = x.mean(dim=1, keepdim=True).detach()
        sigma = x.std(dim=1, keepdim=True, unbiased=False).detach().clamp_min(self.eps)
        x_tilde = self.gamma * ((x - mu) / sigma) + self.beta

        trend = self.moving_avg(x_tilde)
        cycle_in = self._get_cycle_component(self.seq_len, 0, device).unsqueeze(0).expand(batch_size, -1, -1)
        residual = x_tilde - trend - cycle_in

        residual_pred = self.linear_residual(residual.reshape(batch_size, -1))
        trend_pred = self.linear_trend(trend.reshape(batch_size, -1))
        cycle_out = self._get_cycle_component(self.pred_len, self.seq_len, device)
        cycle_target = cycle_out[:, self.target_idx].unsqueeze(0).expand(batch_size, -1)
        y_tilde = residual_pred + trend_pred + cycle_target

        target_mu = mu[:, 0, self.target_idx].unsqueeze(-1)
        target_sigma = sigma[:, 0, self.target_idx].unsqueeze(-1)
        gamma = self.gamma[:, :, self.target_idx].reshape(1, 1)
        beta = self.beta[:, :, self.target_idx].reshape(1, 1)
        return ((y_tilde - beta) / (gamma + self.eps)) * target_sigma + target_mu


class PolynomialFusion(nn.Module):
    def __init__(self, feature_dim, hidden_dim, output_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.mlp_linear = nn.Sequential(nn.Linear(3 * feature_dim, hidden_dim), nn.ReLU())
        self.mlp_interaction = nn.Sequential(nn.Linear(6 * feature_dim, hidden_dim), nn.ReLU())
        self.output_layer = nn.Linear(2 * hidden_dim, output_dim)

    def forward(self, s):
        d = self.feature_dim
        trend, cycle, residual = s[:, :, :d], s[:, :, d:2 * d], s[:, :, 2 * d:3 * d]
        first_order = torch.cat([trend, cycle, residual], dim=-1)
        second_order = torch.cat([
            trend.square(), cycle.square(), residual.square(),
            trend * cycle, trend * residual, cycle * residual
        ], dim=-1)
        linear_feature = self.mlp_linear(first_order)
        interaction_feature = self.mlp_interaction(second_order)
        return self.output_layer(torch.cat([linear_feature, interaction_feature], dim=-1))


class CycleTrendSSCNNModel(nn.Module):
    def __init__(self, seq_len, pred_len, feature_dim, target_idx=0, moving_avg=25, cycle_len=24,
                 fusion_hidden=64, eps=1e-5):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.target_idx, self.cycle_len, self.eps = target_idx, cycle_len, eps
        self.gamma = nn.Parameter(torch.ones(1, 1, feature_dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, feature_dim))
        self.moving_avg = MovingAverage(moving_avg)
        self.cycle_pattern = nn.Parameter(torch.zeros(cycle_len, feature_dim))
        self.fusion = PolynomialFusion(feature_dim, fusion_hidden, feature_dim)
        self.linear_residual = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def _get_cycle_component(self, length, start_pos, device):
        idx = (torch.arange(length, device=device) + start_pos) % self.cycle_len
        return self.cycle_pattern[idx]

    def forward(self, x):
        batch_size, device = x.size(0), x.device
        mu = x.mean(dim=1, keepdim=True).detach()
        sigma = x.std(dim=1, keepdim=True, unbiased=False).detach().clamp_min(self.eps)
        x_tilde = self.gamma * ((x - mu) / sigma) + self.beta

        trend = self.moving_avg(x_tilde)
        cycle_in = self._get_cycle_component(self.seq_len, 0, device).unsqueeze(0).expand(batch_size, -1, -1)
        residual = x_tilde - trend - cycle_in

        residual_pred = self.linear_residual(residual.permute(0, 2, 1)).permute(0, 2, 1)
        trend_pred = self.linear_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)
        cycle_pred = self._get_cycle_component(self.pred_len, self.seq_len, device)
        cycle_pred = cycle_pred.unsqueeze(0).expand(batch_size, -1, -1)

        y_tilde = self.fusion(torch.cat([trend_pred, cycle_pred, residual_pred], dim=-1))
        y_tilde = y_tilde[:, :, self.target_idx]

        target_mu = mu[:, 0, self.target_idx].unsqueeze(-1)
        target_sigma = sigma[:, 0, self.target_idx].unsqueeze(-1)
        gamma = self.gamma[:, :, self.target_idx].reshape(1, 1)
        beta = self.beta[:, :, self.target_idx].reshape(1, 1)
        return ((y_tilde - beta) / (gamma + self.eps)) * target_sigma + target_mu


def build_model(model_name, seq_len, pred_len, feature_dim, target_idx=0, moving_avg=25, cycle_len=24,
                fusion_hidden=64, coarse_kernel=5, local_window=7, gate_hidden=16,
                consistency_eta=1.0, initial_coarse_weight=0.05):
    model_name = model_name.lower()

    if model_name == "cycletrend_sscnn_mg":
        fine_model = CycleTrendSSCNNModel(seq_len, pred_len, feature_dim, target_idx, moving_avg, cycle_len,
                                          fusion_hidden)
        coarse_model = CycleTrendLinearModel(seq_len, pred_len, feature_dim, target_idx, moving_avg, cycle_len)
        return RegimeAdaptiveMultiGranularityModel(
            fine_model=fine_model, coarse_model=coarse_model, target_idx=target_idx,
            coarse_kernel=coarse_kernel, local_window=local_window, gate_hidden=gate_hidden,
            consistency_eta=consistency_eta, initial_coarse_weight=initial_coarse_weight
        )

    raise ValueError("This implementation only supports 'cycletrend_sscnn_mg'.")
