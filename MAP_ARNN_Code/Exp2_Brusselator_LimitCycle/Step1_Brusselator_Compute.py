"""
Step 1: Brusselator Computation Engine
负责动力学仿真、模型训练与门控特征提取，并将所有核心数据固化为 .npz 文件。
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import gaussian_kde
import pandas as pd
import warnings
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)

# =========================================================================
# 1. Parameter Settings
# =========================================================================
DT = 0.05
DISCARD_STEPS = 500
T_EXPERIMENT = 2500
T_TOTAL_GEN = DISCARD_STEPS + T_EXPERIMENT

T_TRAIN_END = 800
T_WARMUP_END = 1000
T_CALIB_START = 1100
T_CALIBRATION_END = 1350
T_DRIFT_START = 1500
T_DRIFT_END = 2200

D_total = 50
D_PRED = 50
L_pred = 10

AC_WINDOW_SIZE = 500
AC_LAG = 25
CURRENT_DIST_WINDOW = 200
STRAY_REF_SIZE = 300
STRAY_K = 20

EMA_ALPHA = 0.05
AC_EMA_ALPHA = 0.05
ALPHA_H = 0.5
ALPHA_W = 0.02
STRAY_EMA_ALPHA = 0.02

RIDGE_LAMBDA = 1.0
GRAND_TUNING_EPOCHS = 30
EPOCHS = 3
LEARNING_RATE = 2e-4


# =========================================================================
# 2. Data Generation
# =========================================================================
def brusselator_system_drift(t, state, b_func, a=1.0):
    x, y = state
    b_val = b_func(t)
    dxdt = a + x ** 2 * y - b_val * x - x
    dydt = b_val * x - x ** 2 * y
    return [dxdt, dydt]


def generate_brusselator_data_aligned(total_steps, dim=50):
    drift_start_time = (DISCARD_STEPS + T_DRIFT_START) * DT
    drift_end_time = (DISCARD_STEPS + T_DRIFT_END) * DT

    def b_schedule(t_val):
        if t_val < drift_start_time:
            return 1.2
        elif t_val < drift_end_time:
            progress = (t_val - drift_start_time) / (drift_end_time - drift_start_time)
            return 1.2 + progress * (2.4 - 1.2)
        else:
            return 2.4

    print(f">>> 正在生成 Brusselator 动力学数据... B 从 1.2 漂移至 2.4 (dt={DT})")
    initial_state = [1.0, 1.0]
    t_eval = np.linspace(0, total_steps * DT, total_steps)

    sol = solve_ivp(lambda t, y: brusselator_system_drift(t, y, b_schedule),
                    (0, total_steps * DT), initial_state, t_eval=t_eval, method='RK45')
    Y_raw = sol.y.T

    if dim > 2:
        Y_final = np.zeros((total_steps, dim))
        Y_final[:, 0:2] = Y_raw
        np.random.seed(101)
        proj_matrix = np.random.randn(2, dim - 2) * 0.5
        Y_final[:, 2:] = np.tanh(Y_raw @ proj_matrix)
    else:
        Y_final = Y_raw
    return Y_final, Y_raw


# =========================================================================
# 3. Fuser & Models
# =========================================================================
class StandardizedGatedFuser(nn.Module):
    def __init__(self, d_feature, n_indicators=5):
        super().__init__()
        self.EPS = 1e-9
        self.register_buffer('base_ind_mean', torch.zeros(n_indicators))
        self.register_buffer('base_ind_std', torch.ones(n_indicators) * 0.1)
        self.register_buffer('risk_ema', torch.tensor(0.0))
        self.spatial_gate_ema = 0.5
        self.struct_gate_ema = 0.5
        self.base_threshold = 4.0
        self.threshold_risk = torch.tensor(self.base_threshold)
        self.calibrated = False

    def calibrate(self, feat_history, ind_history):
        self.base_ind_mean = torch.mean(ind_history, dim=0)
        raw_std = torch.std(ind_history, dim=0)
        min_stds = torch.tensor([0.02, 0.02, 0.02, 0.02, 0.05], device=raw_std.device)
        self.base_ind_std = torch.maximum(raw_std, min_stds)

        scores, _ = self.calculate_normalized_scores(ind_history)
        combined_scores = torch.sum(scores, dim=1)

        robust_median = torch.quantile(combined_scores, 0.50).item()
        robust_mad = torch.median(torch.abs(combined_scores - robust_median)).item()
        robust_mad = max(robust_mad, 0.1)

        robust_baseline = robust_median + 6.0 * robust_mad
        self.threshold_risk = torch.tensor(max(robust_baseline, self.base_threshold))
        self.calibrated = True

    def calculate_normalized_scores(self, raw_indicators):
        z_raw = (raw_indicators - self.base_ind_mean) / (self.base_ind_std + self.EPS)
        z_relu = nn.functional.relu(z_raw)

        norm_lpe = torch.tanh(z_relu[:, 0] / 8.0) * 10.0
        norm_dist = torch.tanh(z_relu[:, 1] / 6.0) * 10.0
        norm_stray = torch.tanh(z_relu[:, 2] / 5.0) * 10.0
        norm_ac = torch.tanh(z_relu[:, 3] / 6.0) * 10.0
        norm_bias = torch.tanh(z_relu[:, 4] / 20.0) * 10.0

        return torch.stack([norm_lpe, norm_dist, norm_stray, norm_ac, norm_bias], dim=1), z_relu

    def forward(self, feature_vector, raw_indicators):
        if not self.calibrated:
            return torch.tensor(0.0), torch.zeros_like(raw_indicators), torch.zeros_like(raw_indicators)

        norm_scores, z_relu = self.calculate_normalized_scores(raw_indicators)
        gate_thresh = 3.5

        target_spatial = torch.sigmoid((norm_scores[:, 1] - gate_thresh) * 2.0)
        target_struct = torch.sigmoid((norm_scores[:, 4] - gate_thresh) * 2.0)

        self.spatial_gate_ema = 0.1 * target_spatial + 0.9 * self.spatial_gate_ema
        self.struct_gate_ema = 0.1 * target_struct + 0.9 * self.struct_gate_ema

        gates = torch.zeros_like(raw_indicators)
        gates[0, 0] = self.struct_gate_ema  # LPE 通道被 struct_gate 锁死
        gates[0, 1] = 1.0
        gates[0, 2] = self.spatial_gate_ema
        gates[0, 3] = 1.0
        gates[0, 4] = 1.0

        final_contribution = norm_scores * gates
        weighted_sum = torch.sum(final_contribution)

        instant_risk = torch.sigmoid((weighted_sum - self.threshold_risk) * 1.0)
        alpha = 0.05 if instant_risk > self.risk_ema else 0.005
        self.risk_ema = alpha * instant_risk + (1 - alpha) * self.risk_ema

        return self.risk_ema, gates, final_contribution.squeeze(0)


class ARNNModel(nn.Module):
    def __init__(self, d_f, l_pred, d_pred):
        super().__init__()
        self.d_f, self.l_pred, self.d_pred = d_f, l_pred, d_pred
        self.register_buffer('A_dl', torch.zeros((self.l_pred - 1) * self.d_pred, self.d_f))

    def forward(self, F_X_last):
        return (self.A_dl @ F_X_last.squeeze()).reshape(self.l_pred - 1, self.d_pred)


def train_ARNN_LSE_differentiable(model, F_X_history, Y_true_history):
    batch_size = F_X_history.shape[0]
    Y_flat = Y_true_history.reshape(batch_size, -1)
    F_T = F_X_history.T
    LHS = F_T @ F_X_history + torch.eye(F_X_history.shape[1], device=F_X_history.device) * RIDGE_LAMBDA
    RHS = F_T @ Y_flat
    try:
        A_opt = torch.linalg.solve(LHS, RHS)
    except:
        A_opt = torch.linalg.pinv(LHS) @ RHS
    model.A_dl.copy_(A_opt.T)
    return torch.sqrt(nn.functional.mse_loss(F_X_history @ A_opt, Y_flat))


class NN_F2(nn.Module):
    def __init__(self, D_in, D_F):
        super().__init__()
        self.fc1 = nn.Linear(D_in, 128)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(128, D_F)

    def forward(self, x): return self.fc2(self.act(self.fc1(x)))


def calculate_hellinger_kde(P_current, Q_ref):
    if len(P_current) < 2 or len(Q_ref) < 2: return 0.0
    try:
        if len(P_current) > 200: P_current = P_current[-200:]
        if len(Q_ref) > 200: Q_ref = Q_ref[-200:]
        data_all = np.concatenate([P_current, Q_ref])
        x_min, x_max = np.min(data_all), np.max(data_all)
        if x_max == x_min: return 0.0
        x_grid = np.linspace(x_min, x_max, 100)
        kde_p = gaussian_kde(P_current, bw_method='scott')(x_grid)
        kde_q = gaussian_kde(Q_ref, bw_method='scott')(x_grid)
        kde_p /= (np.sum(kde_p) + 1e-12)
        kde_q /= (np.sum(kde_q) + 1e-12)
        return np.sqrt(np.sum((np.sqrt(kde_p) - np.sqrt(kde_q)) ** 2)) / np.sqrt(2)
    except:
        return 0.0


def calculate_distribution_distance_Robust(P, Q, scale_factor=None):
    if len(P) < 5 or len(Q) < 5: return 0.0, 0.0, 0.0
    p_np, q_np = np.array(P).flatten(), np.array(Q).flatten()
    dist_h = calculate_hellinger_kde(p_np, q_np)
    p_sort, q_sort = np.sort(p_np), np.sort(q_np)
    if len(p_sort) != len(q_sort):
        q_sort = np.interp(np.linspace(0, 1, len(p_sort)), np.linspace(0, 1, len(q_sort)), q_sort)
    raw_w = np.mean(np.abs(p_sort - q_sort))
    return dist_h, min(raw_w * scale_factor, 1.0) if scale_factor else raw_w, raw_w


def compute_stray_score_manual(curr, pool, k=15):
    if pool is None or len(pool) == 0: return 0.0
    return np.mean(np.sort(np.abs(pool - curr).flatten())[:k])


def calculate_lag_one_ac(win, lag=25):
    if len(win) < lag + 10: return 0.0
    s = np.array(win)
    s = s - np.mean(s)
    if np.std(s) < 1e-9: return 0.0
    return np.abs(np.corrcoef(s[lag:], s[:-lag])[0, 1])


def calculate_adaptive_weights(h_history, w_history):
    score_h, score_w = 1.0 / (np.var(h_history) + 1e-9), 1.0 / (np.var(w_history) + 1e-9)
    total = score_h + score_w
    w_h, w_w = np.clip(score_h / total, 0.2, 0.8), np.clip(score_w / total, 0.2, 0.8)
    return w_h / (w_h + w_w), w_w / (w_h + w_w)


class OnlineRobustScaler:
    def __init__(self):
        self.fitted = False

    def fit(self, d):
        self.med = np.median(d, 0)
        self.iqr = np.percentile(d, 75, 0) - np.percentile(d, 25, 0)
        self.iqr[self.iqr == 0] = 1.0
        self.fitted = True

    def transform(self, d):
        if not self.fitted: return d
        if torch.is_tensor(d): return torch.tensor((d.cpu().numpy() - self.med) / self.iqr, dtype=torch.float64,
                                                   device=d.device)
        return (d - self.med) / self.iqr


class ModelEvaluator:
    def __init__(self, risk_history, train_len, drift_start_step, dt, threshold=0.85):
        self.risk = np.array(risk_history)
        self.train_len = train_len
        self.drift_start = drift_start_step
        self.dt = dt
        self.threshold = threshold
        self.labels = np.zeros(len(self.risk))
        for i in range(len(self.labels)):
            current_step = self.train_len + i
            if current_step >= self.drift_start:
                self.labels[i] = 1.0

    def run_evaluation(self, system_name="System"):
        drift_idx_in_risk = max(0, self.drift_start - self.train_len)
        if drift_idx_in_risk >= len(self.risk): return None
        risk_normal = self.risk[:drift_idx_in_risk]
        risk_drift = self.risk[drift_idx_in_risk:]

        fpr = np.sum(risk_normal > self.threshold) / len(risk_normal) if len(risk_normal) > 0 else 0.0
        tpr = np.sum(risk_drift > self.threshold) / len(risk_drift) if len(risk_drift) > 0 else 0.0

        alarm_indices = np.where(risk_drift > self.threshold)[0]
        delay_time = alarm_indices[0] * self.dt if len(alarm_indices) > 0 else None

        try:
            auc_val = roc_auc_score(self.labels, self.risk)
        except:
            auc_val = 0.0

        return {
            "System": system_name, "FPR": f"{fpr:.4f}", "TPR": f"{tpr:.4f}",
            "AUC": f"{auc_val:.4f}", "Delay (s)": f"{delay_time:.3f}" if delay_time is not None else "N/A"
        }


# =========================================================================
# 4. Main Execution (Compute & Freeze)
# =========================================================================
if __name__ == '__main__':
    print(">>> Initializing MAP-ARNN Computation (Brusselator)...")
    np.random.seed(42)
    torch.manual_seed(42)

    Y_full, Y_raw_2d = generate_brusselator_data_aligned(T_TOTAL_GEN, dim=D_total)
    NOISE_LEVEL = 0.20
    X_full = Y_full + np.random.normal(0, NOISE_LEVEL, Y_full.shape)
    X_data = X_full[DISCARD_STEPS:]
    Y_raw_vis = Y_raw_2d[DISCARD_STEPS:]

    nn_f2 = NN_F2(D_total, D_total)
    arnn = ARNNModel(D_total, L_pred, D_PRED)
    fuser = StandardizedGatedFuser(D_total)
    opt = optim.Adam(list(nn_f2.parameters()), lr=LEARNING_RATE)
    scaler = OnlineRobustScaler()

    # Buffers
    LPE_h, LPE_smooth_h = [], []
    H_h, W_h = [], []
    Stray_h, AC_h = [], []
    Bias_h, Noise_Floor_h = [], []
    Risk_h, Contrib_h, Gates_h = [], [], []
    LPE_buf_dist = []
    Raw_Signal_Buffer = []

    smooth_vec = None
    smooth_mag = 0.0
    smooth_lpe, smooth_rh, smooth_rw, smooth_stray, smooth_ac = 0, 0, 0, 0, 0
    calib_LPE, calib_Dist, calib_Stray, calib_AC, calib_Bias = [], [], [], [], []
    calib_Raw_H, calib_Raw_W = [], []
    raw_w_h = []
    W_SCALE = 1.0
    train_len = 30
    WEIGHT_H, WEIGHT_W = 0.5, 0.5

    scaler.fit(X_data[:T_TRAIN_END])
    print(">>> Running Main Simulation Loop...")

    for t in range(train_len, len(X_data) - L_pred):
        if t % 500 == 0: print(f"   > Processing Step {t}")
        raw_win = X_data[t - train_len:t]
        X_win = torch.tensor(scaler.transform(raw_win), dtype=torch.float64)

        if t <= T_TRAIN_END:
            Y_tar = np.zeros((train_len, L_pred - 1, D_PRED))
            for i in range(train_len):
                Y_tar[i] = scaler.transform(X_data[t - train_len + i + 1: t - train_len + i + L_pred])
            Y_tar = torch.tensor(Y_tar, dtype=torch.float64)

            if t == T_TRAIN_END:
                nn_f2.train()
                for _ in range(GRAND_TUNING_EPOCHS):
                    opt.zero_grad()
                    loss = train_ARNN_LSE_differentiable(arnn, nn_f2(X_win), Y_tar)
                    loss.backward()
                    opt.step()
                nn_f2.eval()
            else:
                for _ in range(EPOCHS):
                    opt.zero_grad()
                    loss = train_ARNN_LSE_differentiable(arnn, nn_f2(X_win), Y_tar)
                    loss.backward()
                    opt.step()

        with torch.no_grad():
            feat = nn_f2(X_win)[-1]
            y_p = arnn(feat)
            y_t = torch.tensor(scaler.transform(X_data[t + 1:t + L_pred]), dtype=torch.float64)

            lpe = torch.mean((y_p - y_t) ** 2).sqrt().item()
            smooth_lpe = EMA_ALPHA * lpe + (1 - EMA_ALPHA) * smooth_lpe
            LPE_h.append(lpe)
            LPE_smooth_h.append(smooth_lpe)

            err = (y_p - y_t).cpu().numpy().flatten()
            mag = np.linalg.norm(err)
            if smooth_vec is None: smooth_vec = np.zeros_like(err)
            smooth_mag = mag if smooth_vec is None else smooth_mag
            smooth_vec = 0.98 * smooth_vec + 0.02 * err
            smooth_mag = 0.96 * smooth_mag + 0.04 * mag
            directional_ratio = np.linalg.norm(smooth_vec) / (smooth_mag + 1e-9)

            if fuser.calibrated:
                base_noise = np.mean(Noise_Floor_h[:len(calib_Bias)]) if len(calib_Bias) > 0 else 0.1
                energy_score = (smooth_mag) / (base_noise + 1e-9)
                trend_bonus = np.log1p(max(0, energy_score - 1.0)) * 0.2
            else:
                trend_bonus = 0.0
            final_bias_score = directional_ratio + trend_bonus
            Bias_h.append(final_bias_score)
            Noise_Floor_h.append(smooth_mag)

            raw_stray = 0.0
            if len(LPE_smooth_h) > STRAY_REF_SIZE:
                raw_stray = compute_stray_score_manual(smooth_lpe, np.array(LPE_smooth_h[-STRAY_REF_SIZE:]), k=STRAY_K)
            smooth_stray = STRAY_EMA_ALPHA * raw_stray + (1 - STRAY_EMA_ALPHA) * smooth_stray
            Stray_h.append(smooth_stray)

            LPE_buf_dist.append(smooth_lpe)
            if len(LPE_buf_dist) > CURRENT_DIST_WINDOW: LPE_buf_dist.pop(0)
            ref_pool = calib_LPE if len(calib_LPE) > 0 else LPE_buf_dist
            rh, rw, _ = calculate_distribution_distance_Robust(LPE_buf_dist, ref_pool, scale_factor=W_SCALE)
            smooth_rh = ALPHA_H * rh + (1 - ALPHA_H) * smooth_rh
            smooth_rw = ALPHA_W * rw + (1 - ALPHA_W) * smooth_rw
            H_h.append(smooth_rh)
            W_h.append(smooth_rw)
            dist_sig = WEIGHT_H * smooth_rh + WEIGHT_W * smooth_rw

            curr_s = scaler.transform(X_data[t:t + 1])[0, 0]
            Raw_Signal_Buffer.append(curr_s)
            if len(Raw_Signal_Buffer) > AC_WINDOW_SIZE: Raw_Signal_Buffer.pop(0)
            raw_ac = calculate_lag_one_ac(Raw_Signal_Buffer, AC_LAG) if len(Raw_Signal_Buffer) > 100 else 0
            smooth_ac = AC_EMA_ALPHA * raw_ac + (1 - AC_EMA_ALPHA) * smooth_ac
            AC_h.append(smooth_ac)

            if T_CALIB_START < t <= T_CALIBRATION_END:
                calib_LPE.append(smooth_lpe)
                calib_Dist.append(dist_sig)
                calib_Stray.append(smooth_stray)
                calib_AC.append(smooth_ac)
                calib_Bias.append(final_bias_score)
                calib_Raw_H.append(rh)
                calib_Raw_W.append(rw)

                if t == T_CALIBRATION_END:
                    print(f"--- Calibration Done. ---")
                    WEIGHT_H, WEIGHT_W = calculate_adaptive_weights(calib_Raw_H, calib_Raw_W)
                    c_stack = torch.tensor(
                        np.stack([calib_LPE, calib_Dist, calib_Stray, calib_AC, calib_Bias], 1)).double()
                    fuser.calibrate(None, c_stack)
                    raw_w_h.append(rw)
                    if len(raw_w_h) > 10: W_SCALE = 1.0 / (np.percentile(raw_w_h, 99) * 2.0)

            # Fusion
            risk = 0.0
            contrib = np.zeros(5)
            gates_record = np.zeros(5)

            if t > T_CALIBRATION_END:
                inds = torch.tensor([smooth_lpe, dist_sig, smooth_stray, smooth_ac, final_bias_score],
                                    dtype=torch.float64)
                r_val, gates, z = fuser(None, inds.unsqueeze(0))
                risk = r_val.item()
                contrib = (z * gates).squeeze().cpu().numpy()
                gates_record = gates.squeeze().cpu().numpy()

            Risk_h.append(risk)
            Contrib_h.append(contrib)
            Gates_h.append(gates_record)

    # --- 5. Data Freezing (固化核心数据) ---
    print("\n>>> Freezing Computation Data...")
    CUT = 50
    valid_range = list(range(train_len + CUT, len(X_data) - L_pred))
    t_ax_pub = np.array(valid_range) * DT

    np.savez('brusselator_frozen_data.npz',
             Y_raw_vis=Y_raw_vis,
             valid_range=valid_range,
             t_ax=t_ax_pub,
             Risk_h=Risk_h,
             Contrib_h=Contrib_h,
             Bias_h=Bias_h,
             Gates_h=Gates_h,
             drift_start_idx=T_DRIFT_START,
             drift_end_idx=T_DRIFT_END,
             DT=DT)

    print("✅ 数据已成功固化为: brusselator_frozen_data.npz")

    # --- 6. Quantitative Evaluation ---
    print("\n" + "=" * 40)
    print("   QUANTITATIVE EVALUATION REPORT")
    print("=" * 40)
    evaluator = ModelEvaluator(
        risk_history=Risk_h,
        train_len=train_len,
        drift_start_step=T_DRIFT_START,
        dt=DT,
        threshold=0.85
    )
    metrics = evaluator.run_evaluation("Brusselator (Limit Cycle)")
    df = pd.DataFrame([metrics])
    print(df.to_markdown(index=False))
    print("=" * 40)
