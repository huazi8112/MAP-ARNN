"""
Step 1: Robustness & Sensitivity Computation Engine
负责运行所有基准模型在不同 SNR 和参数漂移幅度下的压力测试。
将复杂的评估字典数据固化，实现计算与排版的彻底解耦。
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import warnings
import contextlib
import io
import pickle
from scipy.integrate import solve_ivp
from scipy.stats import gaussian_kde
from scipy.sparse import random as sparse_random
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)

# =========================================================================
# 1. 全局配置与时间节点
# =========================================================================
DISCARD_STEPS = 2000
T_EXPERIMENT = 3000
T_TOTAL_GEN = DISCARD_STEPS + T_EXPERIMENT

T_TRAIN_END = 800
T_CALIB_START = 1100
T_CALIBRATION_END = 1350
T_DRIFT_START = 1500
T_DRIFT_END = 2200

DT = 0.01
D_total = 90
D_PRED = 90
L_pred = 10
RIDGE_LAMBDA = 1.0
LEARNING_RATE = 2e-4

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
AC_WINDOW_SIZE = 600
AC_LAG = 25
EPOCHS = 3
GRAND_TUNING_EPOCHS = 30


# =========================================================================
# 2. 数据生成与底层工具
# =========================================================================
def lorenz_system_drift(t, state, rho_func, sigma=10.0, beta=8.0 / 3.0):
    x, y, z = state
    return [sigma * (y - x), x * (rho_func(t) - z) - y, x * y - beta * z]


def generate_lorenz_data_aligned(total_steps, target_rho=28.0, dim=90):
    drift_start_time = (DISCARD_STEPS + T_DRIFT_START) * DT
    drift_end_time = (DISCARD_STEPS + T_DRIFT_END) * DT

    def rho_schedule(t_val):
        if t_val < drift_start_time:
            return 20.0
        elif t_val < drift_end_time:
            return 20.0 + ((t_val - drift_start_time) / (drift_end_time - drift_start_time)) * (target_rho - 20.0)
        else:
            return target_rho

    sol = solve_ivp(lambda t, y: lorenz_system_drift(t, y, rho_schedule),
                    (0, total_steps * DT), [np.sqrt(8 / 3 * 19), np.sqrt(8 / 3 * 19), 19.0],
                    t_eval=np.linspace(0, total_steps * DT, total_steps), method='RK45')
    Y_raw = sol.y.T

    if dim > 3:
        Y_final = np.zeros((total_steps, dim))
        Y_final[:, 0:3] = Y_raw
        np.random.seed(42)
        Y_final[:, 3:] = np.tanh(Y_raw @ np.random.randn(3, dim - 3))
        return Y_final
    return Y_raw


def add_snr_noise(signal, snr_db):
    noise_power = np.mean(signal ** 2) / (10 ** (snr_db / 10.0))
    return signal + np.random.normal(0, np.sqrt(noise_power), signal.shape)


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
    var_h, var_w = np.var(h_hist) + 1e-9, np.var(w_hist) + 1e-9
    score_h, score_w = 1.0 / var_h, 1.0 / var_w
    total = score_h + score_w
    w_h, w_w = np.clip(score_h / total, 0.2, 0.8), np.clip(score_w / total, 0.2, 0.8)
    return w_h / (w_h + w_w), w_w / (w_h + w_w)


# =========================================================================
# 3. 模型定义 (MAP-ARNN & Baselines)
# =========================================================================
class OnlineRobustScaler:
    def __init__(self):
        self.med, self.iqr, self.fitted = None, None, False

    def fit(self, d):
        self.med = np.median(d, 0)
        self.iqr = np.percentile(d, 75, 0) - np.percentile(d, 25, 0)
        self.iqr[self.iqr == 0] = 1.0
        self.fitted = True

    def transform(self, d):
        if not self.fitted: return d
        if torch.is_tensor(d): return torch.tensor((d.cpu().numpy() - self.med) / self.iqr, device=d.device)
        return (d - self.med) / self.iqr


class NN_F2(nn.Module):
    def __init__(self, D_in, D_F):
        super().__init__()
        self.fc1 = nn.Linear(D_in, 128)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(128, D_F)

    def forward(self, x): return self.fc2(self.act(self.fc1(x)))


class ARNNModel(nn.Module):
    def __init__(self, d_f, l_pred, d_pred):
        super().__init__()
        self.d_f, self.l_pred, self.d_pred = d_f, l_pred, d_pred
        self.register_buffer('A_dl', torch.zeros((self.l_pred - 1) * self.d_pred, self.d_f))

    def forward(self, F_X_last):
        vector_in = F_X_last.squeeze()
        if vector_in.dim() == 1:
            flat_prediction = self.A_dl @ vector_in
            return flat_prediction.reshape(self.l_pred - 1, self.d_pred)
        else:
            out = nn.functional.linear(vector_in, self.A_dl)
            return out.reshape(out.shape[0], self.l_pred - 1, self.d_pred)


class StandardizedGatedFuser(nn.Module):
    def __init__(self, d_feature, n_indicators=5):
        super().__init__()
        self.EPS = 1e-9
        self.register_buffer('base_ind_mean', torch.zeros(n_indicators))
        self.register_buffer('base_ind_std', torch.ones(n_indicators) * 0.1)
        self.register_buffer('risk_ema', torch.tensor(0.0))
        self.spatial_gate_ema, self.struct_gate_ema = 0.5, 0.5
        self.base_threshold = 4.0
        self.threshold_risk = torch.tensor(self.base_threshold)
        self.calibrated = False

    def calibrate(self, feat_history, ind_history):
        self.base_ind_mean = torch.mean(ind_history, dim=0)
        raw_std = torch.std(ind_history, dim=0)
        self.base_ind_std = torch.maximum(raw_std, torch.tensor([0.02, 0.02, 0.02, 0.02, 0.05], device=raw_std.device))
        scores, _ = self.calculate_normalized_scores(ind_history)
        combined_scores = torch.sum(scores, dim=1)
        robust_median = torch.quantile(combined_scores, 0.50).item()
        robust_mad = torch.median(torch.abs(combined_scores - robust_median)).item()
        self.threshold_risk = torch.tensor(max(robust_median + 6.0 * max(robust_mad, 0.1), self.base_threshold))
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
        self.spatial_gate_ema = 0.1 * torch.sigmoid((norm_scores[:, 1] - 3.5) * 2.0) + 0.9 * self.spatial_gate_ema
        self.struct_gate_ema = 0.1 * torch.sigmoid((norm_scores[:, 4] - 3.5) * 2.0) + 0.9 * self.struct_gate_ema
        gates = torch.zeros_like(raw_indicators)
        gates[0, 0] = self.struct_gate_ema
        gates[0, 1] = 1.0
        gates[0, 2] = self.spatial_gate_ema
        gates[0, 3] = 1.0
        gates[0, 4] = 1.0
        instant_risk = torch.sigmoid((torch.sum(norm_scores * gates) - self.threshold_risk) * 1.0)
        alpha = 0.05 if instant_risk > self.risk_ema else 0.001
        self.risk_ema = alpha * instant_risk + (1 - alpha) * self.risk_ema
        return self.risk_ema, gates, (norm_scores * gates).squeeze(0)


def train_ARNN_LSE_differentiable(model, F_X_history, Y_true_history):
    Y_flat = Y_true_history.reshape(F_X_history.shape[0], -1)
    LHS = F_X_history.T @ F_X_history + torch.eye(F_X_history.shape[1], device=F_X_history.device) * RIDGE_LAMBDA
    RHS = F_X_history.T @ Y_flat
    try:
        A_opt = torch.linalg.solve(LHS, RHS)
    except:
        A_opt = torch.linalg.pinv(LHS) @ RHS
    model.A_dl.copy_(A_opt.T)
    return torch.sqrt(nn.functional.mse_loss(F_X_history @ A_opt, Y_flat))


# --------- Baselines ---------
class RCTPD_Optimized:
    def __init__(self, input_dim):
        self.N, self.rho, self.alpha, self.Tw = 500, 0.8, 1.0, 300
        np.random.seed(42)
        self.Win = np.random.uniform(-0.5, 0.5, (self.N, input_dim))
        w_res_sparse = sparse_random(self.N, self.N, density=3.0 / self.N,
                                     data_rvs=lambda k: np.random.uniform(-1, 1, k)).toarray()
        self.Wres = w_res_sparse * (self.rho / max(np.max(np.abs(np.linalg.eigvals(w_res_sparse))), 1e-9))
        self.state, self.W_out_prev = np.zeros(self.N), None

    def detect(self, data):
        T = len(data)
        states = np.zeros((T, self.N))
        for t in range(T):
            states[t] = (1 - self.alpha) * self.state + self.alpha * np.tanh(
                np.dot(self.Wres, self.state) + np.dot(self.Win, data[t]))
            self.state = states[t]
        metric, times = [], []
        for t in range(self.Tw, T, 5):
            clf = Ridge(alpha=1e-3, fit_intercept=True)
            clf.fit(states[t - self.Tw: t], data[t - self.Tw: t])
            if self.W_out_prev is not None:
                metric.append(np.linalg.norm(clf.coef_.flatten() - self.W_out_prev))
            else:
                metric.append(0.0)
            times.append(t)
            self.W_out_prev = clf.coef_.flatten()
        return np.convolve(np.interp(np.arange(T), times, metric) if times else np.zeros(T), np.ones(20) / 20,
                           mode='same')


class KER_Baseline:
    def __init__(self): self.model = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05)

    def fit(self, X): self.model.fit(X)

    def detect(self, X): return pd.Series(-self.model.decision_function(X)).rolling(20, min_periods=1).mean().values


class DRE_Baseline:
    def __init__(self):
        self.model = LogisticRegression(solver='liblinear'); self.Tw = 100

    def detect(self, X):
        T, scores = len(X), np.zeros(len(X))
        X_ref, y_ref = X[T_TRAIN_END - self.Tw:T_TRAIN_END], np.zeros(self.Tw)
        for t in range(T_TRAIN_END, T, 5):
            if t + self.Tw > T: break
            X_curr = X[t: t + self.Tw]
            self.model.fit(np.vstack([X_ref, X_curr]), np.concatenate([y_ref, np.ones(self.Tw)]))
            probs = self.model.predict_proba(X_curr)[:, 1]
            scores[t:t + 5] = np.mean(probs / (1 - probs + 1e-9))
        return pd.Series(scores).rolling(20, min_periods=1).mean().values


class DATA_C_Baseline:
    def __init__(self): self.model = IsolationForest(contamination=0.05, random_state=42); self.Tw = 50

    def ext(self, X): return np.hstack([pd.DataFrame(X).rolling(self.Tw).var().fillna(0).values,
                                        pd.DataFrame(X).rolling(self.Tw).mean().fillna(0).values])

    def fit(self, X): self.model.fit(self.ext(X))

    def detect(self, X): return -self.model.decision_function(self.ext(X))


class DATA_R_Baseline:
    def __init__(self): self.model = Ridge(alpha=1.0); self.lag = 10

    def prep(self, X): return np.array([X[i:i + self.lag].flatten() for i in range(len(X) - self.lag)]), np.array(
        [X[i + self.lag] for i in range(len(X) - self.lag)])

    def fit(self, X): x_t, y_t = self.prep(X); self.model.fit(x_t, y_t)

    def detect(self, X):
        x_t, y_t = self.prep(X)
        return pd.Series(
            np.pad(np.mean((self.model.predict(x_t) - y_t) ** 2, axis=1), (self.lag, 0), mode='edge')).rolling(20,
                                                                                                               min_periods=1).mean().values


def train_fnn_and_detect(X):
    lag = 5
    net = nn.Sequential(nn.Linear(D_total * lag, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, D_total))
    opt = optim.Adam(net.parameters(), lr=1e-3)
    x_tr = torch.tensor(np.array([X[i:i + lag].flatten() for i in range(T_TRAIN_END - lag)]), dtype=torch.float64)
    y_tr = torch.tensor(np.array([X[i + lag] for i in range(T_TRAIN_END - lag)]), dtype=torch.float64)
    for _ in range(30):
        opt.zero_grad();
        nn.MSELoss()(net(x_tr), y_tr).backward();
        opt.step()
    with torch.no_grad():
        x_te = torch.tensor(np.array([X[i:i + lag].flatten() for i in range(len(X) - lag)]), dtype=torch.float64)
        y_te = np.array([X[i + lag] for i in range(len(X) - lag)])
        return pd.Series(np.pad(np.mean((net(x_te).numpy() - y_te) ** 2, axis=1), (lag, 0), mode='edge')).rolling(20,
                                                                                                                  min_periods=1).mean().values


# =========================================================================
# 4. 实验评估逻辑
# =========================================================================
def evaluate_map_and_pure(X_data, return_full_history=False):
    nn_f2 = NN_F2(D_total, D_total)
    arnn = ARNNModel(D_total, L_pred, D_PRED)
    fuser = StandardizedGatedFuser(D_total)
    opt = optim.Adam(list(nn_f2.parameters()), lr=LEARNING_RATE)
    scaler = OnlineRobustScaler()
    scaler.fit(X_data[:T_TRAIN_END])

    LPE_smooth_h, Risk_h, Bias_h, Noise_Floor_h = [], [], [], []
    LPE_buf_dist, Raw_Signal_Buffer = [], []
    calib_LPE, calib_Dist, calib_Stray, calib_AC, calib_Bias = [], [], [], [], []
    calib_Raw_H, calib_Raw_W, raw_w_h = [], [], []

    smooth_vec = None;
    smooth_mag = 0.0;
    smooth_lpe = 0;
    smooth_rh = 0;
    smooth_rw = 0;
    smooth_stray = 0;
    smooth_ac = 0
    W_SCALE = 1.0;
    WEIGHT_H, WEIGHT_W = 0.5, 0.5

    alert_time_map, alert_time_pure, threshold_pure = None, None, None
    pure_lpe_buffer = []
    train_len = 30

    for t in range(train_len, len(X_data) - L_pred):
        raw_win = X_data[t - train_len:t]
        X_win = torch.tensor(scaler.transform(raw_win), dtype=torch.float64)

        if t <= T_TRAIN_END:
            Y_tar = np.zeros((train_len, L_pred - 1, D_PRED))
            for i in range(train_len):
                Y_tar[i] = scaler.transform(X_data[t - train_len + i + 1: t - train_len + i + L_pred])
            Y_tar = torch.tensor(Y_tar, dtype=torch.float64)
            current_epochs = GRAND_TUNING_EPOCHS if t == T_TRAIN_END else EPOCHS
            if t == T_TRAIN_END: nn_f2.train()
            for _ in range(current_epochs):
                opt.zero_grad()
                loss = train_ARNN_LSE_differentiable(arnn, nn_f2(X_win), Y_tar)
                loss.backward();
                opt.step()
            if t == T_TRAIN_END: nn_f2.eval()

        with torch.no_grad():
            feat = nn_f2(X_win)[-1]
            y_p = arnn(feat)
            y_t = torch.tensor(scaler.transform(X_data[t + 1:t + L_pred]), dtype=torch.float64)

            lpe = torch.mean((y_p - y_t) ** 2).sqrt().item()
            smooth_lpe = EMA_ALPHA * lpe + (1 - EMA_ALPHA) * smooth_lpe
            LPE_smooth_h.append(smooth_lpe)

            if t <= T_TRAIN_END:
                pure_lpe_buffer.append(smooth_lpe)
            elif t == T_TRAIN_END + 1:
                threshold_pure = np.mean(pure_lpe_buffer) + 4.0 * np.std(pure_lpe_buffer)
            if t > T_TRAIN_END and alert_time_pure is None:
                if smooth_lpe > threshold_pure: alert_time_pure = t

            err = (y_p - y_t).cpu().numpy().flatten()
            mag = np.linalg.norm(err)
            if smooth_vec is None: smooth_vec = np.zeros_like(err); smooth_mag = mag
            smooth_vec = VECTOR_DECAY * smooth_vec + (1 - VECTOR_DECAY) * err
            smooth_mag = SCALAR_DECAY * smooth_mag + (1 - SCALAR_DECAY) * mag
            directional_ratio = np.linalg.norm(smooth_vec) / (smooth_mag + 1e-9)
            trend_bonus = 0.0
            if fuser.calibrated:
                base_noise = np.mean(Noise_Floor_h[:len(calib_Bias)]) if len(calib_Bias) > 0 else 0.1
                energy_score = (smooth_mag) / (base_noise + 1e-9)
                trend_bonus = np.log1p(max(0, energy_score - 1.0)) * 0.2
            final_bias_score = directional_ratio + trend_bonus
            Bias_h.append(final_bias_score);
            Noise_Floor_h.append(smooth_mag)

            raw_stray = 0.0
            if len(LPE_smooth_h) > STRAY_REF_SIZE:
                raw_stray = compute_stray_score_manual(smooth_lpe, np.array(LPE_smooth_h[-STRAY_REF_SIZE:]), k=STRAY_K)
            smooth_stray = STRAY_EMA_ALPHA * raw_stray + (1 - STRAY_EMA_ALPHA) * smooth_stray

            LPE_buf_dist.append(smooth_lpe)
            if len(LPE_buf_dist) > CURRENT_DIST_WINDOW: LPE_buf_dist.pop(0)
            ref_pool = calib_LPE if len(calib_LPE) > 0 else LPE_buf_dist
            rh, rw, _ = calculate_distribution_distance_Robust(LPE_buf_dist, ref_pool, scale_factor=W_SCALE)
            smooth_rh = ALPHA_H * rh + (1 - ALPHA_H) * smooth_rh
            smooth_rw = ALPHA_W * rw + (1 - ALPHA_W) * smooth_rw
            dist_sig = WEIGHT_H * smooth_rh + WEIGHT_W * smooth_rw

            curr_s = scaler.transform(X_data[t:t + 1])[0, 0]
            Raw_Signal_Buffer.append(curr_s)
            if len(Raw_Signal_Buffer) > AC_WINDOW_SIZE: Raw_Signal_Buffer.pop(0)
            raw_ac = calculate_lag_one_ac(Raw_Signal_Buffer, AC_LAG) if len(Raw_Signal_Buffer) > 100 else 0
            smooth_ac = AC_EMA_ALPHA * raw_ac + (1 - AC_EMA_ALPHA) * smooth_ac

            if T_CALIB_START < t <= T_CALIBRATION_END:
                calib_LPE.append(smooth_lpe);
                calib_Dist.append(dist_sig);
                calib_Stray.append(smooth_stray);
                calib_AC.append(smooth_ac);
                calib_Bias.append(final_bias_score)
                calib_Raw_H.append(rh);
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
                if risk > 0.85 and alert_time_map is None: alert_time_map = t
            Risk_h.append(risk)

    if return_full_history:
        pad = len(X_data) - len(Risk_h)
        full_risk = [0.0] * pad + Risk_h
        return full_risk, None

    err_map = abs((alert_time_map - T_DRIFT_START) * DT) if alert_time_map else 15.0
    err_pure = abs((alert_time_pure - T_DRIFT_START) * DT) if alert_time_pure else 15.0
    return err_map, err_pure


def run_baseline_variance(X_data, train_len=800):
    signal = X_data[:, 0]
    window_size = 300
    rolling_var = pd.Series(signal).rolling(window=window_size).var().fillna(0).values
    train_vars = rolling_var[window_size:train_len]
    if len(train_vars) == 0: return 15.0
    threshold = np.mean(train_vars) + 4.0 * np.std(train_vars)
    threshold = max(threshold, np.max(train_vars) * 1.2)
    alert_time = None
    for t in range(T_DRIFT_START, len(rolling_var)):
        if rolling_var[t] > threshold:
            if np.all(rolling_var[t:t + 10] > threshold):
                alert_time = t;
                break
    return abs((alert_time - T_DRIFT_START) * DT) if alert_time else 15.0


def evaluate_detection(scores, name, is_prob=False):
    if is_prob:
        threshold = 0.85
    else:
        safe_zone = scores[200:T_DRIFT_START - 100]
        mean_safe = np.mean(safe_zone);
        std_safe = np.std(safe_zone)
        if name == "RC-TPD":
            std_clamped = max(std_safe, mean_safe * 0.1 + 1e-5)
            threshold = mean_safe + 3.0 * std_clamped
        else:
            threshold = mean_safe + 4.0 * std_safe

    fpr = np.mean(np.array(scores[:T_DRIFT_START]) > threshold)
    alarms = np.where(np.array(scores[T_DRIFT_START:]) > threshold)[0]
    if len(alarms) > 0:
        delay = alarms[0] * DT
        if delay > (T_DRIFT_END - T_DRIFT_START) * DT: delay = 15.0
    else:
        delay = 15.0
    return fpr, delay


# =========================================================================
# 5. 执行数据收集与固化
# =========================================================================
def get_tracking_data():
    print("[1/3] 正在生成时序追踪数据 (Panel A & B)...")
    np.random.seed(42);
    torch.manual_seed(42)
    Y_pure = generate_lorenz_data_aligned(T_TOTAL_GEN, target_rho=28.0)
    X_data = (Y_pure + np.random.normal(0, 0.15, Y_pure.shape))[DISCARD_STEPS:]

    map_risk, _ = evaluate_map_and_pure(X_data, return_full_history=True)
    with contextlib.redirect_stdout(io.StringIO()):
        rc_score = RCTPD_Optimized(D_total).detect(X_data)

    rc_lower, rc_upper = np.percentile(rc_score, 5), np.percentile(rc_score, 95)
    rc_norm = np.clip((rc_score - rc_lower) / (rc_upper - rc_lower + 1e-9), 0, 1.2)
    return np.arange(len(X_data)) * DT, map_risk, rc_norm


def get_sensitivity_data():
    print("[2/3] 正在生成灵敏度测试数据 (Panel C)...")
    rhos = [21.0, 22.0, 24.0, 26.0, 28.0, 30.0]
    res_sens = {'delta': [], 'map': [], 'pure': [], 'var': [], 'map_std': [], 'pure_std': [], 'var_std': []}

    for r in rhos:
        print(f"  -> Testing Rho = {r} (3 trials)")
        e_m_l, e_p_l, e_v_l = [], [], []
        for i in range(3):
            np.random.seed(100 + i);
            torch.manual_seed(100 + i)
            Y_pure = generate_lorenz_data_aligned(T_TOTAL_GEN, target_rho=r)
            X_data = (Y_pure + np.random.normal(0, 0.15, Y_pure.shape))[DISCARD_STEPS:]

            e_m, e_p = evaluate_map_and_pure(X_data)
            e_v = run_baseline_variance(X_data)
            e_m_l.append(e_m);
            e_p_l.append(e_p);
            e_v_l.append(e_v)

        res_sens['delta'].append(r - 20.0)
        res_sens['map'].append(np.mean(e_m_l));
        res_sens['map_std'].append(np.std(e_m_l))
        res_sens['pure'].append(np.mean(e_p_l));
        res_sens['pure_std'].append(np.std(e_p_l))
        res_sens['var'].append(np.mean(e_v_l));
        res_sens['var_std'].append(np.std(e_v_l))
    return res_sens


def get_benchmark_data():
    print("[3/3] 正在生成多模型 SNR 鲁棒性压力测试数据 (Panel D & E)...")
    snr_levels = [20, 15, 10, 5, 0]
    Y_pure_cut = generate_lorenz_data_aligned(T_TOTAL_GEN)[DISCARD_STEPS:]

    plot_data = {
        'MAP-ARNN (Ours)': {'delay': [], 'fpr': [], 'color': '#d62728', 'marker': '*'},
        'RC-TPD': {'delay': [], 'fpr': [], 'color': '#1f77b4', 'marker': 'o'},
        'KER': {'delay': [], 'fpr': [], 'color': '#ff7f0e', 'marker': '^'},
        'DRE': {'delay': [], 'fpr': [], 'color': '#2ca02c', 'marker': 's'},
        'DATA-C': {'delay': [], 'fpr': [], 'color': '#9467bd', 'marker': 'D'},
        'DATA-R': {'delay': [], 'fpr': [], 'color': '#8c564b', 'marker': 'v'},
        'FNN': {'delay': [], 'fpr': [], 'color': '#e377c2', 'marker': 'p'}
    }

    for snr in snr_levels:
        print(f"  -> Testing SNR = {snr} dB", end="", flush=True)
        np.random.seed(42);
        torch.manual_seed(42)
        X_noisy = add_snr_noise(Y_pure_cut, snr)

        with contextlib.redirect_stdout(io.StringIO()):
            map_full, _ = evaluate_map_and_pure(X_noisy, return_full_history=True)
            fpr_map, d_map = evaluate_detection(map_full, "MAP-ARNN", is_prob=True)

            fpr_rc, d_rc = evaluate_detection(RCTPD_Optimized(D_total).detect(X_noisy), "RC-TPD")
            ker = KER_Baseline();
            ker.fit(X_noisy[:T_TRAIN_END])
            fpr_ker, d_ker = evaluate_detection(ker.detect(X_noisy), "KER")
            fpr_dre, d_dre = evaluate_detection(DRE_Baseline().detect(X_noisy), "DRE")
            datac = DATA_C_Baseline();
            datac.fit(X_noisy[:T_TRAIN_END])
            fpr_datac, d_datac = evaluate_detection(datac.detect(X_noisy), "DATA-C")
            datar = DATA_R_Baseline();
            datar.fit(X_noisy[:T_TRAIN_END])
            fpr_datar, d_datar = evaluate_detection(datar.detect(X_noisy), "DATA-R")
            fpr_fnn, d_fnn = evaluate_detection(train_fnn_and_detect(X_noisy), "FNN")
        print(" 完成!")

        plot_data['MAP-ARNN (Ours)']['delay'].append(d_map if d_map < 15.0 else np.nan)
        plot_data['MAP-ARNN (Ours)']['fpr'].append(fpr_map)
        plot_data['RC-TPD']['delay'].append(d_rc if d_rc < 15.0 else np.nan)
        plot_data['RC-TPD']['fpr'].append(fpr_rc)
        plot_data['KER']['delay'].append(d_ker if d_ker < 15.0 else np.nan)
        plot_data['KER']['fpr'].append(fpr_ker)
        plot_data['DRE']['delay'].append(d_dre if d_dre < 15.0 else np.nan)
        plot_data['DRE']['fpr'].append(fpr_dre)
        plot_data['DATA-C']['delay'].append(d_datac if d_datac < 15.0 else np.nan)
        plot_data['DATA-C']['fpr'].append(fpr_datac)
        plot_data['DATA-R']['delay'].append(d_datar if d_datar < 15.0 else np.nan)
        plot_data['DATA-R']['fpr'].append(fpr_datar)
        plot_data['FNN']['delay'].append(d_fnn if d_fnn < 15.0 else np.nan)
        plot_data['FNN']['fpr'].append(fpr_fnn)

    return snr_levels, plot_data


if __name__ == "__main__":
    print("=====================================================")
    print("  启动实验：这可能需要十多分钟时间，请喝杯咖啡耐心等待...")
    print("=====================================================")

    time_axis, map_risk, rc_norm = get_tracking_data()
    res_sens = get_sensitivity_data()
    snr_levels, plot_data = get_benchmark_data()

    print("\n>>> 正在将所有评估数据固化到本地...")

    # 封装复杂字典并保存
    data_payload = {
        'time_axis': time_axis,
        'map_risk': map_risk,
        'rc_norm': rc_norm,
        'res_sens': res_sens,
        'snr_levels': snr_levels,
        'plot_data': plot_data,
        'T_DRIFT_START': T_DRIFT_START,
        'DT': DT
    }

    with open('robustness_frozen_data.pkl', 'wb') as f:
        pickle.dump(data_payload, f)

    print("✅ 压力测试数据已成功固化为: robustness_frozen_data.pkl")
