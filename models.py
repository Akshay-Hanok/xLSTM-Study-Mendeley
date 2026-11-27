"""
models.py — Phase 2 & Phase 6 Model Architectures.

Includes:
- Core xLSTM building blocks: sLSTMCell, mLSTMCell
- Proposed multi-task model: XLSTMModel
- Baseline models: LSTMModel, GRUModel
- Ablation models: XLSTMNoMlstm, XLSTMNoSlstm, XLSTMNoLayerNorm, make_soh_only_model
"""

import torch
import torch.nn as nn

from config import CFG, DEVICE, seed_everything


class sLSTMCell(nn.Module):
    """
    Scalar-Memory LSTM with stabilized exponential gating.

    Equations (per timestep):
      [z, i_g, f_g, o_g] = Linear([x_t; h_{t-1}])
      i_t = exp(clamp(i_g, -10, 10))
      f_t = exp(clamp(f_g, -10, 10))
      n_t = f_t * n_{t-1} + i_t
      c_t = (f_t * c_{t-1} + i_t * tanh(z)) / (n_t + 1e-6)
      h_t = sigmoid(o_g) * tanh(c_t)
    """

    def __init__(self, input_dim: int, units: int):
        super().__init__()
        self.units = units
        self.W = nn.Linear(input_dim + units, 4 * units, bias=True)

    def forward(self, x, states):
        h, c, n = states
        gates = self.W(torch.cat([x, h], dim=-1))
        z, i_g, f_g, o_g = gates.chunk(4, dim=-1)

        i_exp = torch.exp(torch.clamp(i_g, -10, 10))
        f_exp = torch.exp(torch.clamp(f_g, -10, 10))

        n_new = f_exp * n + i_exp
        c_new = (f_exp * c + i_exp * torch.tanh(z)) / (n_new + 1e-6)
        h_new = torch.sigmoid(o_g) * torch.tanh(c_new)
        return h_new, (h_new, c_new, n_new)


class mLSTMCell(nn.Module):
    """
    Matrix-Memory LSTM with covariance-based matrix memory C in R^{d x m}.
    """

    def __init__(self, input_dim: int, units: int, memory_factor: int = 4):
        super().__init__()
        self.units = units
        self.mem_dim = units // memory_factor
        combined = input_dim + units
        self.Wq = nn.Linear(combined, units)
        self.Wk = nn.Linear(combined, self.mem_dim)
        self.Wv = nn.Linear(combined, units)
        self.Wi = nn.Linear(combined, units)
        self.Wf = nn.Linear(combined, units)
        self.Wo = nn.Linear(combined, units)

    def forward(self, x, states):
        h, C = states
        combined = torch.cat([x, h], dim=-1)

        q = self.Wq(combined)
        k = self.Wk(combined) / (self.mem_dim ** 0.5)
        v = self.Wv(combined)
        i = torch.exp(torch.clamp(self.Wi(combined), -10, 10))
        f = torch.exp(torch.clamp(self.Wf(combined), -10, 10))
        o = torch.sigmoid(self.Wo(combined))

        vk = torch.einsum("bi,bj->bij", v, k)
        C_new = f.unsqueeze(-1) * C + i.unsqueeze(-1) * vk

        q_s = q[:, :self.mem_dim].unsqueeze(-1)
        h_raw = torch.bmm(C_new, q_s).squeeze(-1)

        norm = torch.norm(h_raw, dim=-1, keepdim=True)
        h_new = o * torch.tanh(h_raw / (norm + 1e-6))
        return h_new, (h_new, C_new)


class XLSTMModel(nn.Module):
    """
    Deep xLSTM for joint SOH estimation and RUL prediction.
    Input (B, T, F) -> mLSTM -> LayerNorm + Dropout -> sLSTM -> LayerNorm + Dropout -> MLP -> (SOH, RUL).
    """

    def __init__(self, window_size: int, n_features: int,
                 units: int = 64, dropout: float = 0.20,
                 mem_factor: int = 4):
        super().__init__()
        self.window_size = window_size
        self.units = units
        self.mem_dim = units // mem_factor

        self.mlstm = mLSTMCell(n_features, units, mem_factor)
        self.norm1 = nn.LayerNorm(units)
        self.drop1 = nn.Dropout(dropout)

        self.slstm = sLSTMCell(units, units // 2)
        self.norm2 = nn.LayerNorm(units // 2)
        self.drop2 = nn.Dropout(dropout)

        self.dense = nn.Linear(units // 2, 32)
        self.gelu = nn.GELU()

        self.out_soh = nn.Linear(32, 1)
        self.out_rul = nn.Linear(32, 1)

    def forward(self, x):
        B = x.size(0)

        h_m = torch.zeros(B, self.units, device=x.device)
        C = torch.zeros(B, self.units, self.mem_dim, device=x.device)
        for t in range(self.window_size):
            h_m, (h_m, C) = self.mlstm(x[:, t, :], (h_m, C))
        m_out = self.drop1(self.norm1(h_m))

        h_s = torch.zeros(B, self.units // 2, device=x.device)
        c_s = torch.zeros(B, self.units // 2, device=x.device)
        n_s = torch.ones(B, self.units // 2, device=x.device)
        h_s, (h_s, c_s, n_s) = self.slstm(m_out, (h_s, c_s, n_s))
        s_out = self.drop2(self.norm2(h_s))

        shared = self.gelu(self.dense(s_out))
        return self.out_soh(shared), self.out_rul(shared)


class LSTMModel(nn.Module):
    """Vanilla LSTM baseline — 2 stacked LSTM layers with dual heads."""

    def __init__(self, window_size: int, n_features: int,
                 hidden: int = 128, n_layers: int = 2, dropout: float = 0.20):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.bn = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        self.dense1 = nn.Linear(hidden, 64)
        self.dense2 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.out_soh = nn.Linear(32, 1)
        self.out_rul = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.drop(out)
        out = self.relu(self.dense1(out))
        out = self.drop(out)
        out = self.relu(self.dense2(out))
        return self.out_soh(out), self.out_rul(out)


class GRUModel(nn.Module):
    """GRU baseline — 2 stacked GRU layers with dual heads."""

    def __init__(self, window_size: int, n_features: int,
                 hidden: int = 128, n_layers: int = 2, dropout: float = 0.20):
        super().__init__()
        self.gru = nn.GRU(
            n_features, hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.bn = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        self.dense1 = nn.Linear(hidden, 64)
        self.dense2 = nn.Linear(64, 32)
        self.relu = nn.ReLU()
        self.out_soh = nn.Linear(32, 1)
        self.out_rul = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.drop(out)
        out = self.relu(self.dense1(out))
        out = self.drop(out)
        out = self.relu(self.dense2(out))
        return self.out_soh(out), self.out_rul(out)


# ══════════════════════════════════════════════════════════════
#  Ablation Variant Architectures (Phase 6)
# ══════════════════════════════════════════════════════════════

class XLSTMNoMlstm(nn.Module):
    """Ablation: sLSTM only — remove matrix-memory (mLSTM) block."""

    def __init__(self, window_size: int, n_features: int,
                 units: int = 64, dropout: float = 0.2):
        super().__init__()
        self.window_size = window_size
        self.units = units
        self.input_proj = nn.Linear(n_features, units)
        self.slstm = sLSTMCell(units, units)
        self.norm = nn.LayerNorm(units)
        self.drop = nn.Dropout(dropout)
        self.dense = nn.Linear(units, 32)
        self.gelu = nn.GELU()
        self.out_soh = nn.Linear(32, 1)
        self.out_rul = nn.Linear(32, 1)

    def forward(self, x):
        B = x.size(0)
        h = torch.zeros(B, self.units, device=x.device)
        c = torch.zeros(B, self.units, device=x.device)
        n = torch.ones(B, self.units, device=x.device)
        for t in range(self.window_size):
            xt = self.input_proj(x[:, t, :])
            h, (h, c, n) = self.slstm(xt, (h, c, n))
        out = self.drop(self.norm(h))
        out = self.gelu(self.dense(out))
        return self.out_soh(out), self.out_rul(out)


class XLSTMNoSlstm(nn.Module):
    """Ablation: mLSTM only — remove scalar-memory aggregation (sLSTM)."""

    def __init__(self, window_size: int, n_features: int,
                 units: int = 64, dropout: float = 0.2, mem_factor: int = 4):
        super().__init__()
        self.window_size = window_size
        self.units = units
        self.mem_dim = units // mem_factor
        self.mlstm = mLSTMCell(n_features, units, mem_factor)
        self.norm = nn.LayerNorm(units)
        self.drop = nn.Dropout(dropout)
        self.dense = nn.Linear(units, 32)
        self.gelu = nn.GELU()
        self.out_soh = nn.Linear(32, 1)
        self.out_rul = nn.Linear(32, 1)

    def forward(self, x):
        B = x.size(0)
        h = torch.zeros(B, self.units, device=x.device)
        C = torch.zeros(B, self.units, self.mem_dim, device=x.device)
        for t in range(self.window_size):
            h, (h, C) = self.mlstm(x[:, t, :], (h, C))
        out = self.drop(self.norm(h))
        out = self.gelu(self.dense(out))
        return self.out_soh(out), self.out_rul(out)


class XLSTMNoLayerNorm(nn.Module):
    """Ablation: Remove all LayerNorm layers."""

    def __init__(self, window_size: int, n_features: int,
                 units: int = 64, dropout: float = 0.2, mem_factor: int = 4):
        super().__init__()
        self.window_size = window_size
        self.units = units
        self.mem_dim = units // mem_factor
        self.mlstm = mLSTMCell(n_features, units, mem_factor)
        self.drop1 = nn.Dropout(dropout)
        self.slstm = sLSTMCell(units, units // 2)
        self.drop2 = nn.Dropout(dropout)
        self.dense = nn.Linear(units // 2, 32)
        self.gelu = nn.GELU()
        self.out_soh = nn.Linear(32, 1)
        self.out_rul = nn.Linear(32, 1)

    def forward(self, x):
        B = x.size(0)
        h_m = torch.zeros(B, self.units, device=x.device)
        C = torch.zeros(B, self.units, self.mem_dim, device=x.device)
        for t in range(self.window_size):
            h_m, (h_m, C) = self.mlstm(x[:, t, :], (h_m, C))
        m_out = self.drop1(h_m)
        h_s = torch.zeros(B, self.units // 2, device=x.device)
        c_s = torch.zeros(B, self.units // 2, device=x.device)
        n_s = torch.ones(B, self.units // 2, device=x.device)
        h_s, (h_s, c_s, n_s) = self.slstm(m_out, (h_s, c_s, n_s))
        out = self.drop2(h_s)
        out = self.gelu(self.dense(out))
        return self.out_soh(out), self.out_rul(out)


def make_soh_only_model(window_size: int, n_features: int,
                        units: int = 64, dropout: float = 0.2,
                        mem_factor: int = 4) -> XLSTMModel:
    """Return full xLSTM model for SOH-only ablation training (lambda_RUL = 0)."""
    return XLSTMModel(window_size, n_features, units, dropout, mem_factor)


def build_main_models(cfg: dict = CFG, device: torch.device = DEVICE) -> dict:
    """Instantiate fresh xLSTM, LSTM, and GRU models moved to target device."""
    n_feat = len(cfg["final_features"])
    w_size = cfg["window_size"]
    return {
        "xLSTM": XLSTMModel(
            window_size=w_size,
            n_features=n_feat,
            units=cfg["xlstm_units"],
            dropout=cfg["xlstm_dropout"],
            mem_factor=cfg["xlstm_mem_factor"],
        ).to(device),
        "LSTM": LSTMModel(
            window_size=w_size,
            n_features=n_feat,
            hidden=128,
            n_layers=2,
            dropout=0.20,
        ).to(device),
        "GRU": GRUModel(
            window_size=w_size,
            n_features=n_feat,
            hidden=128,
            n_layers=2,
            dropout=0.20,
        ).to(device),
    }


def count_parameters(model: nn.Module) -> int:
    """Return trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    seed_everything(CFG["random_seed"])
    n_feat = len(CFG["final_features"])
    w = CFG["window_size"]

    m_xlstm = XLSTMModel(w, n_feat, units=CFG["xlstm_units"],
                         dropout=CFG["xlstm_dropout"], mem_factor=CFG["xlstm_mem_factor"])
    x_dummy = torch.randn(4, w, n_feat)
    soh_out, rul_out = m_xlstm(x_dummy)
    print("xLSTM architecture check passed")
    print(f"   Input  : {list(x_dummy.shape)}")
    print(f"   SOH out: {list(soh_out.shape)}")
    print(f"   RUL out: {list(rul_out.shape)}")
    print(f"   xLSTM parameters: {count_parameters(m_xlstm):,}")

    for name, cls in [("LSTM", LSTMModel), ("GRU", GRUModel)]:
        m = cls(w, n_feat)
        print(f"   {name:5s} parameters: {count_parameters(m):,}")
