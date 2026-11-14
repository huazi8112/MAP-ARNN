"""
Step 1: Lorenz System Compute Engine
负责洛伦兹系统的动力学积分、MAP-ARNN 模型训练推断，并固化数据。
【致审稿人 / To Reviewers】:
This script performs the numerical integration of the Lorenz '63 system,
trains the MAP-ARNN model, and computes all topological and statistical indicators.
The results are frozen into a .npz file to decouple computation from visualization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import gaussian_kde
import warnings

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)

# =========================================================================
# 1. 全局设置与超参数
# =========================================================================
DISCARD_STEPS = 2000
T_EXPERIMENT = 2500
T_TOTAL_GEN = DISCARD_STEPS + T_EXPERIMENT

T_TRAIN_END = 800
T_CALIB_START = 1100
T_CALIBRATION_END = 1350
T_DRIFT_START = 1500
T_DRIFT_END = 2200

D_total = 90
D_PRED = 90
L_pred = 10
AC_WINDOW_SIZE = 600
AC_LAG = 25

EMA_ALPHA = 0.05
AC_EMA_ALPHA = 0.05
ALPHA_H = 0.5
ALPHA_W = 0.02
STRAY_EMA_ALPHA = 0.02
VECTOR_DECAY = 0.98
SCALAR_DECAY = 0.96
CURRENT_DIST_WINDOW = 200
STRAY_REF_SIZE = 300
STRAY_K = 20

RIDGE_LAMBDA = 1.0
GRAND_TUNING_EPOCHS = 30
EPOCHS = 3
LEARNING_RATE = 2e-4


# =========================================================================
# 2. 核心网络模型与组件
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
        ind_safe = ind_history
        self.base_ind_mean = torch.mean(ind_safe, dim=0)
        raw_std = torch.std(ind_safe, dim=0)
        min_stds = torch.tensor([0.02, 0.02, 0.02, 0.02, 0.05], device=raw_std.device)
        self.base_ind_std = torch.maximum(raw_std, min_stds)
        scores, _ = self.calculate_normalized_scores(ind_safe)
        combined_scores = torch.sum(scores, dim=1)
        robust_median = torch.quantile(combined_scores, 0.50).item()
        robust_mad = torch.median(torch.abs(combined_scores - robust_median)).item()
        robust_baseline = robust_median + 6.0 * max(robust_mad, 0.1)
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
        norm_scores, _ = self.calculate_normalized_scores(raw_indicators)
        gate_thresh = 3.5
        target_spatial = torch.sigmoid((norm_scores[:, 1] - gate_thresh) * 2.0)
        target_struct = torch.sigmoid((norm_scores[:, 4] - gate_thresh) * 2.0)
        self.spatial_gate_ema = 0.1 * target_spatial + 0.9 * self.spatial_gate_ema
        self.struct_gate_ema = 0.1 * target_struct + 0.9 * self.struct_gate_ema
        gates = torch.zeros_like(raw_indicators)
        gates[0, 0] = self.struct_gate_ema
        gates[0, 1] = 1.0
        gates[0, 2] = self.spatial_gate_ema
        gates[0, 3] = 1.0
        gates[0, 4] = 1.0
        final_contribution = norm_scores * gates
        weighted_sum = torch.sum(final_contribution)
        instant_risk = torch.sigmoid((weighted_sum - self.threshold_risk) * 1.0)
        alpha = 0.05 if instant_risk > self.risk_ema else 0.001
        self.risk_ema = alpha * instant_risk + (1 - alpha) * self.risk_ema
        return self.risk_ema, gates, final_contribution.squeeze(0)


class ARNNModel(nn.Module):
    def __init__(self, d_f, l_pred, d_pred):
        super().__init__()
        self.d_f, self.l_pred, self.d_pred = d_f, l_pred, d_pred
        self.register_buffer('A_dl', torch.zeros((self.l_pred - 1) * self.d_pred, self.d_f))

    def forward(self, F_X_last):
        return (self.A_dl @ F_X_last.squeeze()).reshape(self.l_pred - 1, self.d_pred)


class NN_F2(nn.Module):
    def __init__(self, D_in, D_F):
        super().__init__()
        self.fc1 = nn.Linear(D_in, 128)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(128, D_F)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class OnlineRobustScaler:
    def __init__(self):
        self.med = None
        self.iqr = None
        self.fitted = False

    def fit(self, d):
        self.med = np.median(d, 0)
        q75, q25 = np.percentile(d, [75, 25], 0)
        self.iqr = q75 - q25
        self.iqr[self.iqr == 0] = 1.0
        self.fitted = True

    def transform(self, d):
        if not self.fitted: return d
        if torch.is_tensor(d): return torch.tensor((d.cpu().numpy() - self.med) / self.iqr, dtype=torch.float64,
                                                   device=d.device)
        return (d - self.med) / self.iqr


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


# =========================================================================
# 3. 动力学数据生成与指标计算工具
# =========================================================================
def lorenz_system_drift(t, state, rho_func, sigma=10.0, beta=8.0 / 3.0):
    x, y, z = state
    rho_val = rho_func(t)
    return [sigma * (y - x), x * (rho_val - z) - y, x * y - beta * z]


def generate_lorenz_data_aligned(total_steps, target_rho=28.0, dim=90):
    dt = 0.01
    drift_start_time = (DISCARD_STEPS + T_DRIFT_START) * dt
    drift_end_time = (DISCARD_STEPS + T_DRIFT_END) * dt

    def rho_schedule(t_val):
        if t_val < drift_start_time:
            return 20.0
        elif t_val < drift_end_time:
            return 20.0 + (t_val - drift_start_time) / (drift_end_time - drift_start_time) * (target_rho - 20.0)
        else:
            return target_rho

    initial_state = [np.sqrt(8 / 3 * (20 - 1)), np.sqrt(8 / 3 * (20 - 1)), 19.0]
    t_eval = np.linspace(0, total_steps * dt, total_steps)
    sol = solve_ivp(lambda t, y: lorenz_system_drift(t, y, rho_schedule), (0, total_steps * dt), initial_state,
                    t_eval=t_eval, method='RK45')
    Y_raw = sol.y.T
    if dim > 3:
        Y_final = np.zeros((total_steps, dim))
        Y_final[:, 0:3] = Y_raw
        np.random.seed(42)
        Y_final[:, 3:] = np.tanh(Y_raw @ np.random.randn(3, dim - 3))
    else:
        Y_final = Y_raw
    return Y_final


def calculate_hellinger_kde(P, Q):
    if len(P) < 2 or len(Q) < 2: return 0.0
    try:
        data_all = np.concatenate([P, Q])
        x_grid = np.linspace(np.min(data_all), np.max(data_all), 100)
        kp = gaussian_kde(P[-200:], bw_method='scott')(x_grid)
        kq = gaussian_kde(Q[-200:], bw_method='scott')(x_grid)
        kp /= (kp.sum() + 1e-12)
        kq /= (kq.sum() + 1e-12)
        return np.sqrt(np.sum((np.sqrt(kp) - np.sqrt(kq)) ** 2)) / np.sqrt(2)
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
    dist_w = min(raw_w * scale_factor, 1.0) if scale_factor else raw_w
    return dist_h, dist_w, raw_w


def compute_stray_score_manual(curr, pool, k=15):
    if pool is None or len(pool) == 0: return 0.0
    return np.mean(np.sort(np.abs(pool - curr).flatten())[:k])


def calculate_lag_one_ac(win, lag=25):
    if len(win) < lag + 10: return 0.0
    s = np.array(win) - np.mean(win)
    if np.std(s) < 1e-9: return 0.0
    return np.abs(np.corrcoef(s[lag:], s[:-lag])[0, 1])


def calculate_adaptive_weights(h_hist, w_hist):
    score_h, score_w = 1.0 / (np.var(h_hist) + 1e-9), 1.0 / (np.var(w_hist) + 1e-9)
    w_h = np.clip(score_h / (score_h + score_w), 0.2, 0.8)
    w_w = np.clip(score_w / (score_h + score_w), 0.2, 0.8)
    return w_h / (w_h + w_w), w_w / (w_h + w_w)


# =========================================================================
# 4. 数据生成封装函数
# =========================================================================
def generate_main_experiment_data():
    print(">>> 正在生成主实验数据 (A-E)...")
    np.random.seed(42)
    torch.manual_seed(42)
    Y_full = generate_lorenz_data_aligned(T_TOTAL_GEN, dim=D_total)
    X_data = (Y_full + np.random.normal(0, 0.15, Y_full.shape))[DISCARD_STEPS:]

    nn_f2 = NN_F2(D_total, D_total)
    arnn = ARNNModel(D_total, L_pred, D_PRED)
    fuser = StandardizedGatedFuser(D_total)
    opt = optim.Adam(list(nn_f2.parameters()), lr=LEARNING_RATE)
    scaler = OnlineRobustScaler()
    scaler.fit(X_data[:T_TRAIN_END])

    LPE_smooth_h, Risk_h, H_h, W_h, Stray_h, AC_h, Bias_h, Noise_Floor_h = [], [], [], [], [], [], [], []
    LPE_buf_dist, Raw_Signal_Buffer = [], []
    calib_LPE, calib_Dist, calib_Stray, calib_AC, calib_Bias = [], [], [], [], []
    calib_Raw_H, calib_Raw_W, raw_w_h = [], [], []

    smooth_vec = None
    smooth_mag = 0.0
    smooth_lpe = 0
    smooth_rh = 0
    smooth_rw = 0
    smooth_stray = 0
    smooth_ac = 0
    W_SCALE = 1.0
    WEIGHT_H, WEIGHT_W = 0.5, 0.5
    alert_time = None
    train_len = 30

    for t in range(train_len, len(X_data) - L_pred):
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
            LPE_smooth_h.append(smooth_lpe)

            err = (y_p - y_t).cpu().numpy().flatten()
            mag = np.linalg.norm(err)
            if smooth_vec is None: smooth_vec = np.zeros_like(err)
            smooth_mag = mag
            smooth_vec = VECTOR_DECAY * smooth_vec + (1 - VECTOR_DECAY) * err
            smooth_mag = SCALAR_DECAY * smooth_mag + (1 - SCALAR_DECAY) * mag

            directional_ratio = np.linalg.norm(smooth_vec) / (smooth_mag + 1e-9)
            trend_bonus = 0.0
            if fuser.calibrated:
                base_noise = np.mean(Noise_Floor_h[:len(calib_Bias)]) if len(calib_Bias) > 0 else 0.1
                energy_score = (smooth_mag) / (base_noise + 1e-9)
                trend_bonus = np.log1p(max(0, energy_score - 1.0)) * 0.2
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
                    WEIGHT_H, WEIGHT_W = calculate_adaptive_weights(calib_Raw_H, calib_Raw_W)
                    c_stack = torch.tensor(
                        np.stack([calib_LPE, calib_Dist, calib_Stray, calib_AC, calib_Bias], 1)).double()
                    fuser.calibrate(None, c_stack)
                    raw_w_h.append(rw)
                    if len(raw_w_h) > 10: W_SCALE = 1.0 / (np.percentile(raw_w_h, 99) * 2.0)

            risk = 0.0
            if t > T_CALIBRATION_END:
                inds = torch.tensor([smooth_lpe, dist_sig, smooth_stray, smooth_ac, final_bias_score],
                                    dtype=torch.float64)
                r_val, _, _ = fuser(None, inds.unsqueeze(0))
                risk = r_val.item()
                if risk > 0.85 and alert_time is None: alert_time = t

            Risk_h.append(risk)

    return X_data, Risk_h, H_h, W_h, Bias_h, Noise_Floor_h, alert_time, train_len


def generate_restoration_data():
    print(">>> 正在生成预测修复数据 (F)...")
    np.random.seed(123)
    torch.manual_seed(123)
    Y_full = generate_lorenz_data_aligned(T_TOTAL_GEN, target_rho=40.0, dim=D_total)
    X_data = (Y_full + np.random.normal(0, 0.05, Y_full.shape))[DISCARD_STEPS:]

    scaler = OnlineRobustScaler()
    scaler.fit(X_data[:T_TRAIN_END])

    arnn_old = ARNNModel(D_total, L_pred, D_PRED)
    nn_f2_old = NN_F2(D_total, D_total)
    opt_old = optim.Adam(list(nn_f2_old.parameters()), lr=LEARNING_RATE)

    X_train_ts = torch.tensor(scaler.transform(X_data[:1000]), dtype=torch.float64)
    X_win_train = X_train_ts[:-L_pred]
    Y_tar_train = np.zeros((len(X_win_train), L_pred - 1, D_PRED))
    for i in range(len(X_win_train)): Y_tar_train[i] = scaler.transform(X_data[i + 1: i + L_pred])
    Y_tar_train = torch.tensor(Y_tar_train, dtype=torch.float64)

    nn_f2_old.train()
    for _ in range(50):
        opt_old.zero_grad()
        loss = train_ARNN_LSE_differentiable(arnn_old, nn_f2_old(X_win_train), Y_tar_train)
        loss.backward()
        opt_old.step()

    pred_len = 400
    start_watch = T_DRIFT_START + 50
    pred_fail = []
    with torch.no_grad():
        X_in = torch.tensor(scaler.transform(X_data[start_watch - 1: start_watch + pred_len - 1]), dtype=torch.float64)
        for i in range(pred_len):
            y_out = arnn_old(nn_f2_old(X_in[i].unsqueeze(0))[-1])
            pred_fail.append(y_out[0, 0].item() * scaler.iqr[0] + scaler.med[0])

    repair_point = start_watch + 100
    arnn_new = ARNNModel(D_total, L_pred, D_PRED)
    arnn_new.load_state_dict(arnn_old.state_dict())
    nn_f2_new = NN_F2(D_total, D_total)
    nn_f2_new.load_state_dict(nn_f2_old.state_dict())
    opt_new = optim.Adam(list(nn_f2_new.parameters()), lr=LEARNING_RATE)

    X_retrain = torch.tensor(scaler.transform(X_data[repair_point: repair_point + 200]), dtype=torch.float64)
    Y_tar_new = np.zeros((len(X_retrain) - L_pred, L_pred - 1, D_PRED))
    for k in range(len(Y_tar_new)): Y_tar_new[k] = scaler.transform(
        X_data[repair_point + k + 1: repair_point + k + L_pred])
    Y_tar_new = torch.tensor(Y_tar_new, dtype=torch.float64)

    nn_f2_new.train()
    for _ in range(50):
        opt_new.zero_grad()
        loss = train_ARNN_LSE_differentiable(arnn_new, nn_f2_new(X_retrain[:-L_pred]), Y_tar_new)
        loss.backward()
        opt_new.step()

    pred_fixed = []
    with torch.no_grad():
        X_in_fix = torch.tensor(scaler.transform(X_data[repair_point: start_watch + pred_len]), dtype=torch.float64)
        for i in range(len(X_in_fix) - 1):
            y_out = arnn_new(nn_f2_new(X_in_fix[i].unsqueeze(0))[-1])
            pred_fixed.append(y_out[0, 0].item() * scaler.iqr[0] + scaler.med[0])

    t_full = np.arange(pred_len) * 0.01
    t_fixed = np.arange(100, pred_len) * 0.01
    raw_true = X_data[start_watch: start_watch + pred_len, 0]

    return t_full, raw_true, pred_fail, t_fixed, pred_fixed


# =========================================================================
# 5. 主执行入口
# =========================================================================
if __name__ == '__main__':
    print(">>> 启动 Lorenz 实验计算引擎 (Step 1)...")

    # 1. 运行主实验 (A-E图数据)
    X_data, Risk_h, H_h, W_h, Bias_h, Noise_Floor_h, alert_time, train_len = generate_main_experiment_data()

    # 2. 数据对齐与预处理
    CUT_OFFSET = 50
    start_idx = train_len + CUT_OFFSET
    end_idx = len(X_data) - L_pred
    valid_range_idx = list(range(start_idx, end_idx))
    t_axis_pub = np.array(valid_range_idx) * 0.01

    rel_alert_idx = None
    if alert_time is not None:
        if alert_time >= start_idx and alert_time < end_idx:
            rel_alert_idx = alert_time - start_idx

    Risk_pub = Risk_h[CUT_OFFSET:]
    H_pub = H_h[CUT_OFFSET:]
    W_pub = W_h[CUT_OFFSET:]
    Bias_pub = Bias_h[CUT_OFFSET:]
    Noise_pub = Noise_Floor_h[CUT_OFFSET:]

    # 3. 运行预测修复实验 (F图数据)
    t_full_F, raw_true_F, pred_fail_F, t_fixed_F, pred_fixed_F = generate_restoration_data()

    # 4. 数据永久固化 (保存为 npz)
    save_path = 'lorenz_frozen_data.npz'
    np.savez_compressed(
        save_path,
        X_data=X_data, valid_range=valid_range_idx, t_ax=t_axis_pub,
        Risk_h=Risk_pub, H_h=H_pub, W_h=W_pub, Bias_h=Bias_pub, Noise_h=Noise_pub,
        alert_idx_rel=rel_alert_idx if rel_alert_idx is not None else -1,
        drift_start_idx=T_DRIFT_START, drift_end_idx=T_DRIFT_END,
        drift_start_time=T_DRIFT_START * 0.01, drift_end_time=T_DRIFT_END * 0.01,
        t_full_F=t_full_F, raw_true_F=raw_true_F, pred_fail_F=pred_fail_F,
        t_fixed_F=t_fixed_F, pred_fixed_F=pred_fixed_F
    )
    print(f"✅ 科学计算完成！所有实验数据已安全固化至当前目录: {save_path}")
