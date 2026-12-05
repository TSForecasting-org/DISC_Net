import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiGranularityConsistencyLoss(nn.Module):
    """
    Multi-granularity dynamic supervision loss:
    L = L_pred + lambda_aux(e) * (L_fine + L_coarse) + lambda_cons(e) * L_cons
    """
    requires_last_value = False
    requires_model_outputs = True

    def __init__(self, aux_weight=0.1, aux_decay=3.0, consistency_weight=0.01,
                 consistency_growth=3.0, eps=1e-8):
        super().__init__()
        if aux_weight < 0 or consistency_weight < 0:
            raise ValueError("aux_weight and consistency_weight must be non-negative.")
        if aux_decay < 0 or consistency_growth < 0:
            raise ValueError("aux_decay and consistency_growth must be non-negative.")
        self.aux_weight = float(aux_weight)
        self.aux_decay = float(aux_decay)
        self.consistency_weight = float(consistency_weight)
        self.consistency_growth = float(consistency_growth)
        self.eps = float(eps)

    @staticmethod
    def _align(predictions, targets):
        if predictions.shape == targets.shape: return targets
        if predictions.numel() != targets.numel():
            raise ValueError(f"Prediction and target shapes are incompatible: {predictions.shape} vs {targets.shape}")
        return targets.reshape_as(predictions)

    def forward(self, outputs, targets, epoch=0, total_epochs=1):
        if not isinstance(outputs, dict):
            raise ValueError("MultiGranularityConsistencyLoss requires model output to be a dictionary.")

        required = {"pred", "fine_pred", "coarse_pred", "consistency_weight"}
        missing = required.difference(outputs)
        if missing: raise KeyError(f"Model output is missing required fields: {sorted(missing)}")

        pred, fine_pred, coarse_pred = outputs["pred"], outputs["fine_pred"], outputs["coarse_pred"]
        targets = self._align(pred, targets)
        fine_targets, coarse_targets = self._align(fine_pred, targets), self._align(coarse_pred, targets)

        loss_pred = F.mse_loss(pred, targets)
        loss_fine = F.mse_loss(fine_pred, fine_targets)
        loss_coarse = F.mse_loss(coarse_pred, coarse_targets)

        cons_error = (fine_pred - coarse_pred).pow(2).reshape(fine_pred.shape[0], -1).mean(dim=1)
        sample_weight = outputs["consistency_weight"].reshape(-1).to(device=pred.device, dtype=pred.dtype)
        loss_cons = (sample_weight * cons_error).sum() / sample_weight.sum().clamp_min(self.eps)

        progress = min(max(float(epoch) / max(int(total_epochs) - 1, 1), 0.0), 1.0)
        current_aux = self.aux_weight * math.exp(-self.aux_decay * progress)
        current_cons = self.consistency_weight * (1.0 - math.exp(-self.consistency_growth * progress))
        weighted_aux = current_aux * (loss_fine + loss_coarse)
        weighted_cons = current_cons * loss_cons
        total_loss = loss_pred + weighted_aux + weighted_cons

        coarse_weight = outputs.get("coarse_weight")
        mean_coarse_weight = coarse_weight.detach().mean().item() if coarse_weight is not None else float("nan")

        return total_loss, {
            "loss_pred": loss_pred.item(), "loss_fine": loss_fine.item(), "loss_coarse": loss_coarse.item(),
            "loss_cons": loss_cons.item(), "weighted_aux": weighted_aux.item(),
            "weighted_cons": weighted_cons.item(), "loss_total": total_loss.item(),
            "aux_weight": current_aux, "consistency_weight": current_cons,
            "mean_coarse_weight": mean_coarse_weight,
        }


def build_criterion(loss_type="mse", aux_weight=0.1, aux_decay=3.0, consistency_weight=0.01, consistency_growth=3.0):
    loss_type = loss_type.lower()

    if loss_type == "mse": return nn.MSELoss()
    if loss_type == "mg_consistency":
        return MultiGranularityConsistencyLoss(
            aux_weight, aux_decay, consistency_weight, consistency_growth,
        )

    raise ValueError(f"Unsupported loss_type: {loss_type}")
