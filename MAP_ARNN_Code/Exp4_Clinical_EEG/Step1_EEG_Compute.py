"""
Step 1: Clinical EEG Computation Engine
负责真实癫痫脑电数据的预处理、在线训练与自适应门控推断。
将所有核心指标固化为 .npz 文件，实现计算与排版的彻底解耦。
"""

import matplotlib

try:
    matplotlib.use('TkAgg')
except:
    pass

import mne
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import warnings
from scipy.stats import gaussian_kde
import os

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)

# =========================================================================
# 1. 环境与参数设置
# =========================================================================
import os

# 1. 自动获取当前脚本的绝对路径 (即 .../Exp4_Clinical_EEG)
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. 向上退一级到项目根目录，然后进入 data 文件夹找到 edf 文件
# 这就是相对路径的“工业级”写法，发给审稿人也能直接跑通
EDF_PATH = os.path.join(current_dir, "..", "data", "chb01_03.edf")

D_TOTAL = 23
D_PRED = D_TOTAL
L_PRED = 20
AC_WINDOW_SIZE = 2048
AC_LAG = 50

OFFSET_SEC = 2000
SEIZURE_TIME = 2996

EMA_ALPHA = 0.05
AC_EMA_ALPHA = 0.05
ALPHA_H = 0.5
ALPHA_W = 0.02
STRAY_EMA_ALPHA = 0.02
VECTOR_DECAY = 0.995
SCALAR_DECAY = 0.96

LPE_SMOOTH_WINDOW = 150
CURRENT_DIST_WINDOW = 200
STRAY_REF_SIZE = 300
STRAY_K = 20

RIDGE_LAMBDA = 10.0
EPOCHS = 1
LEARNING_RATE = 1e-3

MIN_NOISE_FLOOR = 4.0


# =========================================================================
# 2. 核心网络与 Fuser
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
        print("\n--- [FUSER] Calibrating ---")
        ind_safe = ind_history
        self.base_ind_mean = torch.mean(ind_safe, dim=0)
        raw_std = torch.std(ind_safe, dim=0)

        min_stds = torch.tensor([0.05, 0.05, 0.05, 0.05, 0.05], device=raw_std.device)
        self.base_ind_std = torch.maximum(raw_std, min_stds)

        scores, _ = self.calculate_normalized_scores(ind_safe)
        combined_scores = torch.sum(scores, dim=1)

        robust_median = torch.quantile(combined_scores, 0.50).item()
        robust_mad = torch.median(torch.abs(combined_scores - robust_median)).item()
        robust_mad = max(robust_mad, 0.1)

        robust_baseline = robust_median + 6.0 * robust_mad
        self.threshold_risk = torch.tensor(max(robust_baseline, self.base_threshold))
        print(f"    > Threshold: {self.threshold_risk.item():.4f}")
        self.calibrated = True

    def calculate_normalized_scores(self, raw_indicators):
        z_raw = (raw_indicators - self.base_ind_mean) / (self.base_ind_std + self.EPS)
        z_relu = nn.functional.relu(z_raw)

        norm_lpe = torch.tanh(z_relu[:, 0] / 8.0) * 10.0
        norm_dist = torch.tanh(z_relu[:, 1] / 6.0) * 10.0
        norm_stray = torch.tanh(z_relu[:, 2] / 5.0) * 10.0
        norm_ac = torch.tanh(z_relu[:, 3] / 6.0) * 10.0
        norm_bias = torch.tanh(z_relu[:, 4] / 5.0) * 10.0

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
        gates[0, 0] = torch.max(self.struct_gate_ema, torch.tensor(0.5))
        gates[0, 1] = 1.0
        gates[0, 2] = self.spatial_gate_ema
        gates[0, 3] = 1.0
        gates[0, 4] = 1.0

        final_contribution = norm_scores * gates
        weighted_sum = torch.sum(final_contribution)

        bias_score_norm = final_contribution[0, 4]
        lpe_score_norm = final_contribution[0, 0]
        dist_score_norm = final_contribution[0, 1]

        cross_val = torch.sigmoid((lpe_score_norm + dist_score_norm - 1.0) * 2.0)
        bias_bonus = torch.relu(bias_score_norm - 7.5) * 2.0 * cross_val

        final_activation = weighted_sum + bias_bonus
        instant_risk = torch.sigmoid((final_activation - self.threshold_risk) * 1.0)

        alpha = 0.05 if instant_risk > self.risk_ema else 0.0005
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

    def forward(self, x): return self.fc2(self.act(self.fc1(x)))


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


class OnlineRobustScaler:
    def __init__(self):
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


def calculate_hellinger_kde(P_current, Q_ref):
    if len(P_current) < 2 or len(Q_ref) < 2: return 0.0
    try:
        P_current = P_current[-200:] if len(P_current) > 200 else P_current
        Q_ref = Q_ref[-200:] if len(Q_ref) > 200 else Q_ref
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
    if len(p_sort) != len(q_sort): q_sort = np.interp(np.linspace(0, 1, len(p_sort)), np.linspace(0, 1, len(q_sort)),
                                                      q_sort)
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


# =========================================================================
# 3. Main Computation Loop
# =========================================================================
if __name__ == '__main__':
    print(f">>> 步骤 1: 正在从 {EDF_PATH} 读取临床脑电数据...")
    raw = mne.io.read_raw_edf(EDF_PATH, preload=True, verbose=False)
    FS = int(raw.info['sfreq'])
    DT = 1.0 / FS
    print(f"    > 检测到采样率: {FS} Hz")

    T_TRAIN_END = int(400 * FS)
    T_CALIB_START = int(500 * FS)
    T_CALIBRATION_END = int(900 * FS)

    raw.filter(0.5, 70.0, verbose=False)
    raw.notch_filter(50, verbose=False)
    raw.crop(tmin=OFFSET_SEC, tmax=3050)
    X_raw_numpy = raw.get_data().T

    scaler = OnlineRobustScaler()
    scaler.fit(X_raw_numpy[:int(400 * FS)])

    nn_f2 = NN_F2(D_TOTAL, D_TOTAL)
    arnn = ARNNModel(D_TOTAL, L_PRED, D_PRED)
    fuser = StandardizedGatedFuser(D_TOTAL)
    opt = optim.Adam(nn_f2.parameters(), lr=LEARNING_RATE)

    Risk_h, Contrib_h = [], []
    H_h, W_h, LPE_h, LPE_smooth_h = [], [], [], []
    Stray_h, AC_h, Bias_h, Noise_Floor_h = [], [], [], []

    calib_Bias_DirRatio, calib_Mag_History = [], []
    calib_LPE, calib_Dist, calib_Stray, calib_AC = [], [], [], []
    calib_Raw_H, calib_Raw_W = [], []
    LPE_buf_dist, Raw_Signal_Buffer = [], []

    smooth_vec = None
    smooth_mag, smooth_lpe, smooth_rh, smooth_rw, smooth_stray, smooth_ac = 0.0, 0, 0, 0, 0, 0
    W_SCALE, WEIGHT_H, WEIGHT_W = 1.0, 0.5, 0.5

    base_noise_clean = MIN_NOISE_FLOOR
    SQUELCH_HARD_MIN = 2.0
    SMART_SQUELCH_LPE = 2.5

    print(">>> 步骤 2: 开始在线学习与因果监控...")
    train_len = 30
    step_size = 25

    for t in range(train_len, len(X_raw_numpy) - L_PRED, step_size):
        if t % (500 * FS) == 0: print(f"    > 监控时间点: {t / FS + OFFSET_SEC:.1f}s")

        raw_win = X_raw_numpy[t - train_len:t]
        X_win = torch.tensor(scaler.transform(raw_win), dtype=torch.float64)

        if t < T_TRAIN_END:
            Y_tar_np = np.zeros((train_len, L_PRED - 1, D_PRED))
            for i in range(train_len):
                Y_tar_np[i] = scaler.transform(X_raw_numpy[t - train_len + i + 1: t - train_len + i + L_PRED])
            Y_tar = torch.tensor(Y_tar_np, dtype=torch.float64)
            for _ in range(EPOCHS):
                opt.zero_grad()
                loss = train_ARNN_LSE_differentiable(arnn, nn_f2(X_win), Y_tar)
                loss.backward()
                opt.step()

        with torch.no_grad():
            feat = nn_f2(X_win)[-1]
            y_pred = arnn(feat)
            y_true = torch.tensor(scaler.transform(X_raw_numpy[t + 1:t + L_PRED]), dtype=torch.float64)

            lpe = torch.mean((y_pred - y_true) ** 2).sqrt().item()
            smooth_lpe = EMA_ALPHA * lpe + (1 - EMA_ALPHA) * smooth_lpe
            LPE_h.append(lpe)
            LPE_smooth_h.append(smooth_lpe)

            err = (y_pred - y_true).cpu().numpy().flatten()
            mag = np.linalg.norm(err)
            if smooth_vec is None: smooth_vec = np.zeros_like(err); smooth_mag = mag
            smooth_vec = VECTOR_DECAY * smooth_vec + (1 - VECTOR_DECAY) * err
            smooth_mag = SCALAR_DECAY * smooth_mag + (1 - SCALAR_DECAY) * mag
            directional_ratio = np.linalg.norm(smooth_vec) / max(smooth_mag, 1e-6)

            if fuser.calibrated:
                energy_score = (smooth_mag) / (base_noise_clean + 1e-9)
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
            ref_pool = np.array(calib_LPE)[-200:] if len(calib_LPE) > 100 else np.array(LPE_buf_dist)
            rh, rw, _ = calculate_distribution_distance_Robust(LPE_buf_dist, ref_pool, scale_factor=W_SCALE)
            smooth_rh = ALPHA_H * rh + (1 - ALPHA_H) * smooth_rh
            smooth_rw = ALPHA_W * rw + (1 - ALPHA_W) * smooth_rw
            H_h.append(smooth_rh)
            W_h.append(smooth_rw)
            dist_sig = WEIGHT_H * smooth_rh + WEIGHT_W * smooth_rw

            curr_s = scaler.transform(X_raw_numpy[t:t + 1])[0, 0]
            Raw_Signal_Buffer.append(curr_s)
            if len(Raw_Signal_Buffer) > AC_WINDOW_SIZE: Raw_Signal_Buffer.pop(0)
            raw_ac = calculate_lag_one_ac(Raw_Signal_Buffer, AC_LAG) if len(Raw_Signal_Buffer) >= AC_LAG + 50 else 0.0
            smooth_ac = AC_EMA_ALPHA * raw_ac + (1 - AC_EMA_ALPHA) * smooth_ac
            AC_h.append(smooth_ac)

            if T_CALIB_START < t <= T_CALIBRATION_END:
                calib_LPE.append(smooth_lpe)
                calib_Dist.append(dist_sig)
                calib_Stray.append(smooth_stray)
                calib_AC.append(smooth_ac)
                calib_Bias_DirRatio.append(directional_ratio)
                calib_Mag_History.append(smooth_mag)
                calib_Raw_H.append(rh)
                calib_Raw_W.append(rw)

                if t >= T_CALIBRATION_END - step_size:
                    print(f"--- 预热期与校准期结束 ---")
                    measured_median_noise = np.median(calib_Mag_History)
                    base_noise_clean = max(measured_median_noise, MIN_NOISE_FLOOR)

                    recalculated_bias_history = []
                    for d_ratio, mag_val in zip(calib_Bias_DirRatio, calib_Mag_History):
                        e_score = mag_val / (base_noise_clean + 1e-9)
                        bonus = np.log1p(max(0, e_score - 1.0)) * 0.2
                        recalculated_bias_history.append(d_ratio + bonus)

                    h_arr, w_arr = np.array(calib_Raw_H), np.array(calib_Raw_W)
                    iqr_h = max(np.percentile(h_arr, 75) - np.percentile(h_arr, 25), 0.05)
                    iqr_w = max(np.percentile(w_arr, 75) - np.percentile(w_arr, 25), 0.05)
                    W_SCALE = iqr_h / (iqr_w + 1e-9)
                    WEIGHT_H, WEIGHT_W = calculate_adaptive_weights(h_arr, w_arr * W_SCALE)

                    calib_lpe_arr = np.array(calib_LPE)
                    lpe_p99 = np.percentile(calib_lpe_arr, 99)
                    calculated_thresh = lpe_p99 + 0.5
                    SMART_SQUELCH_LPE = max(calculated_thresh, SQUELCH_HARD_MIN)

                    c_stack = torch.tensor(
                        np.stack([calib_LPE, calib_Dist, calib_Stray, calib_AC, recalculated_bias_history], 1)).double()
                    fuser.calibrate(None, c_stack)

            risk = 0.0
            contrib = np.zeros(5)
            if t > T_CALIBRATION_END:
                if smooth_lpe < SMART_SQUELCH_LPE:
                    inds = torch.zeros(5, dtype=torch.float64)
                else:
                    inds = torch.tensor([smooth_lpe, dist_sig, smooth_stray, smooth_ac, final_bias_score],
                                        dtype=torch.float64)

                r_val, gates, z = fuser(None, inds.unsqueeze(0))
                risk = r_val.item()
                contrib = (z * gates).squeeze().cpu().numpy()

            Risk_h.append(risk)
            Contrib_h.append(contrib)

    print(">>> 步骤 3: 固化计算数据...")
    # 只提取绘图所需的第一通道，极大地缩小了 numpy 数据大小
    np.savez('eeg_frozen_data.npz',
             X_raw_ch0=X_raw_numpy[:, 0],
             Risk_h=Risk_h,
             LPE_smooth_h=LPE_smooth_h,
             Bias_h=Bias_h,
             OFFSET_SEC=OFFSET_SEC,
             SEIZURE_TIME=SEIZURE_TIME,
             FS=FS,
             DT=DT,
             step_size=step_size,
             SMART_SQUELCH_LPE=SMART_SQUELCH_LPE)

    print("✅ 癫痫监控数据已固化至: eeg_frozen_data.npz")
