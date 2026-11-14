import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from scipy.interpolate import make_interp_spline
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import warnings

warnings.filterwarnings("ignore")

# =========================================================================
# 1. 全局学术出版风格设置 (纯净原生字体)
# =========================================================================
plt.style.use('default')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# 全局暴力提升字号
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 14


# =========================================================================
# 2. 画图核心函数
# =========================================================================
def generate_lorenz_unified_figure(
        X_data, valid_range, t_ax, Risk_h, H_h, W_h, Bias_h, Noise_h, alert_idx_rel, drift_start_idx, drift_end_idx,
        drift_start_time, drift_end_time,
        t_full_F, raw_true_F, pred_fail_F, t_fixed_F, pred_fixed_F
):
    print(">>> 正在渲染综合大图...")
    # 稍微压缩高度，让布局更紧凑
    fig = plt.figure(figsize=(16, 20), dpi=300)

    # 布局网格划分
    gs_main = gridspec.GridSpec(3, 1, height_ratios=[1.2, 1, 1], hspace=0.35)
    gs_top = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs_main[0], width_ratios=[1.7, 0.05, 1.5], wspace=0.1,
                                              hspace=0.35)

    gs_A_area = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_top[:, 0], height_ratios=[1, 0.03],
                                                 width_ratios=[0.25, 0.5, 0.25], hspace=0.05)
    axA = fig.add_subplot(gs_A_area[0, :], projection='3d')
    cax = fig.add_subplot(gs_A_area[1, 1])

    axA.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    axB = fig.add_subplot(gs_top[0, 2])
    axC = fig.add_subplot(gs_top[1, 2], sharex=axB)
    axD = fig.add_subplot(gs_top[2, 2], sharex=axB)

    axE = fig.add_subplot(gs_main[1])
    axF = fig.add_subplot(gs_main[2])

    def align_len(arr, target_len):
        arr = np.array(arr)
        if len(arr) > target_len: return arr[-target_len:]
        if len(arr) < target_len: return np.pad(arr, (target_len - len(arr), 0), 'edge')
        return arr

    # -------------------------------------------------------------------------
    # Plot A: 3D 相空间演化
    # -------------------------------------------------------------------------
    smooth_win = 20
    x_raw = pd.Series(X_data[valid_range, 0]).rolling(window=smooth_win, center=True).mean().bfill().ffill().values
    y_raw = pd.Series(X_data[valid_range, 1]).rolling(window=smooth_win, center=True).mean().bfill().ffill().values
    z_raw = pd.Series(X_data[valid_range, 2]).rolling(window=smooth_win, center=True).mean().bfill().ffill().values

    if len(x_raw) > 50:
        indices = np.arange(len(x_raw))
        indices_new = np.linspace(indices.min(), indices.max(), len(indices) * 5)
        x = make_interp_spline(indices, x_raw, k=3)(indices_new)
        y = make_interp_spline(indices, y_raw, k=3)(indices_new)
        z = make_interp_spline(indices, z_raw, k=3)(indices_new)
        t_smooth = make_interp_spline(indices, t_ax, k=1)(indices_new)
    else:
        x, y, z, t_smooth = x_raw, y_raw, z_raw, t_ax

    points = np.array([x, y, z]).T.reshape(-1, 1, 3)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors_cmap = ["#4363d8", "#4363d8", "#3cb44b", "#e6b800", "#e6194B"]
    my_cmap = LinearSegmentedColormap.from_list("phase_cmap", colors_cmap, N=512)
    norm = plt.Normalize(t_smooth.min(), t_smooth.max())

    lc = Line3DCollection(segments, cmap=my_cmap, norm=norm, alpha=0.7, linewidth=1.5)
    lc.set_array(t_smooth)
    axA.add_collection(lc)

    z_floor = z.min() - (z.max() - z.min()) * 0.15
    shadow_points = np.array([x, y, np.full_like(z, z_floor)]).T.reshape(-1, 1, 3)
    shadow_segments = np.concatenate([shadow_points[:-1], shadow_points[1:]], axis=1)
    axA.add_collection(Line3DCollection(shadow_segments, colors='#808080', alpha=0.08, linewidth=1.0))

    axA.set_xlim(x.min(), x.max())
    axA.set_ylim(y.min(), y.max())
    axA.set_zlim(z_floor, z.max())

    if alert_idx_rel is not None:
        interp_idx = min(len(x) - 1, alert_idx_rel * 5)
        axA.scatter(x[interp_idx], y[interp_idx], z[interp_idx], color='#ff3333', s=400, marker='*', edgecolors='white',
                    zorder=200)
        axA.plot([x[interp_idx], x[interp_idx]], [y[interp_idx], y[interp_idx]], [z_floor, z[interp_idx]],
                 linestyle='--', color='gray', alpha=0.5)

        # 【字体修复 1】：剔除 $...$ 引擎，使用纯文本 t={:.1f}s
        txt = axA.text(x[interp_idx], y[interp_idx], z[interp_idx] + 8,
                       "Early Warning\nt={:.1f}s".format(t_ax[alert_idx_rel]),
                       color='black', fontsize=14, fontweight='bold', ha='center',
                       bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ff3333", alpha=0.9))
        txt.set_in_layout(False)

    axA.set_title("A. Topological Phase Space Evolution", loc='left', fontweight='bold', pad=10)
    axA.view_init(elev=22, azim=-55)
    axA.axis('off')

    sm = ScalarMappable(cmap=my_cmap, norm=norm)
    sm.set_array(t_smooth)
    cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cbar.set_label('Time Evolution (s)', fontsize=14, fontweight='bold')
    cbar.outline.set_edgecolor('none')
    cbar.solids.set_edgecolor("face")

    # -------------------------------------------------------------------------
    # Plot B, C, D: 统计指标时间序列
    # -------------------------------------------------------------------------
    plot_len = len(valid_range)
    risk_plot = align_len(Risk_h, plot_len)
    w_plot = align_len(W_h, plot_len)
    h_plot = align_len(H_h, plot_len)
    bias_plot = align_len(Bias_h, plot_len)
    noise_plot = align_len(Noise_h, plot_len)

    def style_axis(ax_obj, title):
        ax_obj.axvspan(drift_start_time, t_ax.max(), color='#FFF8F0', alpha=1.0, zorder=0)
        if alert_idx_rel:
            ax_obj.axvline(t_ax[alert_idx_rel], color='#ff3333', linestyle='--', linewidth=2.0, alpha=0.8)
        ax_obj.set_title(title, loc='left', fontweight='bold')
        ax_obj.grid(True, linestyle='-', color='#f0f0f0', alpha=1.0)
        ax_obj.spines['top'].set_visible(False)
        ax_obj.spines['right'].set_visible(False)

    style_axis(axB, "B. Universal Risk Probability")
    axB.plot(t_ax, risk_plot, color='#1a1a1a', linewidth=2.5, zorder=5)
    axB.fill_between(t_ax, risk_plot, 0, color='#ff3333', alpha=0.15, zorder=4)
    axB.axhline(0.85, color='#ff3333', linestyle=':', linewidth=2.0)
    axB.set_ylabel("Probability", fontweight='bold')
    axB.set_ylim(-0.05, 1.1)
    axB.tick_params(labelbottom=False)

    style_axis(axC, "C. Statistical Divergence Metrics")
    axC.plot(t_ax, w_plot, color='#E69F00', linewidth=2.5, label='Wasserstein', zorder=5)
    axC.plot(t_ax, h_plot, color='#009E73', linewidth=2.5, linestyle='--', label='Hellinger', zorder=5)
    axC.set_ylabel("Distance", fontweight='bold')
    axC.legend(loc='upper left', frameon=False)
    axC.tick_params(labelbottom=False)

    style_axis(axD, "D. Bias-Noise Decoupling Mechanism")
    axD.plot(t_ax, bias_plot, color='#D55E00', linewidth=2.5, label='Bias', zorder=5)
    ax_bias_twin = axD.twinx()
    ax_bias_twin.plot(t_ax, noise_plot, color='#999999', linewidth=1.5, alpha=0.4, label='Noise', zorder=3)
    ax_bias_twin.spines['top'].set_visible(False)
    axD.set_ylabel("Bias Score", color='#D55E00', fontweight='bold')
    axD.set_xlabel("Time (s)", fontweight='bold')
    axD.set_xlim(t_ax.min(), t_ax.max())

    # -------------------------------------------------------------------------
    # Plot E: 异常定位与报警
    # -------------------------------------------------------------------------
    # 【字体修复 2】：剔除 $...$ 引擎，使用纯文本 (x, y, z)
    l1, = axE.plot(t_ax, X_data[valid_range, 0], color='#1f77b4', alpha=0.15, linewidth=1.0,
                   label='System State (x, y, z)')
    axE.plot(t_ax, X_data[valid_range, 1], color='#1f77b4', alpha=0.15, linewidth=1.0)
    axE.plot(t_ax, X_data[valid_range, 2], color='#1f77b4', alpha=0.15, linewidth=1.0)
    axE.set_ylabel('System State\n(Background)', color='gray', fontweight='bold')
    axE.set_xlabel('Time (s)', fontweight='bold')
    axE.set_ylim(-35, 65)

    axE_twin = axE.twinx()
    indicator_smooth = pd.Series(bias_plot).rolling(window=20, center=True).mean().bfill().values
    l2, = axE_twin.plot(t_ax, indicator_smooth, color='#d62728', linewidth=3.0, label='Anomaly Intensity (Bias)')
    axE_twin.set_ylabel('Anomaly Intensity Index', color='#d62728', fontweight='bold')
    axE_twin.spines['right'].set_color('#d62728')
    axE_twin.spines['right'].set_linewidth(1.5)

    drift_idx = np.searchsorted(t_ax, drift_start_time)
    if drift_idx < len(indicator_smooth):
        y_pos = indicator_smooth[drift_idx]
        # 【字体修复 3】：使用原生 Unicode (t̂ₚ) 替代 $\hat{t}_p$
        axE_twin.annotate('t̂ₚ (Drift Start)', xy=(drift_start_time, y_pos),
                          xytext=(drift_start_time, y_pos + 0.3),
                          arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                          ha='center', fontweight='bold', fontsize=14)

    axE_twin.axvline(drift_end_time, color='gray', linestyle=':', linewidth=2.0, alpha=0.6)
    axE_twin.text(drift_end_time + 0.2, np.max(indicator_smooth) * 0.9, 'Drift End', color='gray', rotation=90,
                  fontsize=14)

    if alert_idx_rel is not None:
        alert_t = t_ax[alert_idx_rel]
        l3 = axE_twin.axvline(alert_t, color='#d62728', linestyle='--', alpha=0.8, linewidth=2.0,
                              label='Early Detection')
        axE_twin.text(alert_t + 0.5, np.min(indicator_smooth), 'Detection', color='#d62728', fontweight='bold',
                      fontsize=14)
    else:
        l3, = axE_twin.plot([], [], color='#d62728', linestyle='--', label='Early Detection')

    axE_twin.legend([l1, l2, l3], [l.get_label() for l in [l1, l2, l3]], loc='upper left', frameon=True,
                    bbox_to_anchor=(0.015, 0.96), facecolor='white', framealpha=0.9, edgecolor='#cccccc')

    axE.set_xlim(0, 25.0)
    axE.set_title("E. MAP-ARNN Tracking Performance under Drift", loc='left', fontweight='bold')

    # -------------------------------------------------------------------------
    # Plot F: 修复预测效果
    # -------------------------------------------------------------------------
    axF.plot(t_full_F, raw_true_F, 'k', linewidth=2.0, label='Ground Truth', zorder=1)
    axF.plot(t_full_F, pred_fail_F, '#1F77B4', linestyle='--', linewidth=2.0, alpha=0.8,
             label='Prediction (No Detection)')
    valid_len = min(len(t_fixed_F), len(pred_fixed_F))
    axF.plot(t_fixed_F[:valid_len], pred_fixed_F[:valid_len], '#D62728', linewidth=2.5,
             label='Prediction (After Detection)')

    axF.axvline(x=1.0, color='gray', linestyle=':', linewidth=2.5)
    axF.text(1.02, max(raw_true_F) * 0.9, 'Detection & Retraining\nTriggered Here', fontsize=14)

    axins = inset_axes(axF, width="30%", height="40%", loc='lower left', borderpad=3)
    zoom_s, zoom_e = 100, 200
    axins.plot(t_full_F[zoom_s:zoom_e], raw_true_F[zoom_s:zoom_e], 'k')
    axins.plot(t_full_F[zoom_s:zoom_e], pred_fail_F[zoom_s:zoom_e], '#1F77B4', linestyle='--')
    axins.plot(t_fixed_F[:100], pred_fixed_F[:100], '#D62728', linewidth=2.5)
    axins.set_xticks([])
    axins.set_yticks([])
    axins.set_title("Zoom: Retraining Effect", fontsize=12, fontweight='bold')
    axF.add_patch(
        Rectangle((1.0, min(raw_true_F)), 1.0, max(raw_true_F) - min(raw_true_F), fill=False, ec='gray', ls=':',
                  alpha=0.7))

    axF.set_xlabel('Time Steps (post-drift)', fontweight='bold')
    axF.set_ylabel('System State (x)', fontweight='bold')

    axF.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9,
               edgecolor='#cccccc', bbox_to_anchor=(0.015, 0.96))

    axF.set_title('F. Utility: Prediction Restoration after Detection', loc='left', fontweight='bold')
    axF.set_xlim(0, 4.0)

    # ================= 终极对齐术 =================
    # 强制图 B, C, D 左侧 Y 轴标签垂直对齐
    fig.align_ylabels([axB, axC, axD])
    # 强制图 E, F 左侧 Y 轴标签垂直对齐
    fig.align_ylabels([axE, axF])

    # -------------------------------------------------------------------------
    # 统一保存机制
    # -------------------------------------------------------------------------
    SAVE_DIR = r"./output_figures"
    os.makedirs(SAVE_DIR, exist_ok=True)

    fig.subplots_adjust(left=0.06, right=0.94, top=0.96, bottom=0.05)

    pdf_path = os.path.join(SAVE_DIR, 'Figure2_Unified_Lorenz.pdf')
    png_path = os.path.join(SAVE_DIR, 'Figure2_Unified_Lorenz.png')

    plt.savefig(pdf_path, format='pdf', dpi=600, transparent=False)
    plt.savefig(png_path, format='png', dpi=600, transparent=False)

    print(f"\n✅ 统一组图生成成功！\n文件已保存至：\n - {pdf_path}\n - {png_path}")


# =========================================================================
# 3. 主执行入口
# =========================================================================
if __name__ == '__main__':
    print(">>> 正在加载 Lorenz 固化数据...")
    try:
        data = np.load('lorenz_frozen_data.npz')
    except FileNotFoundError:
        raise Exception("找不到 lorenz_frozen_data.npz，请先运行 Step1_Lorenz_Compute.py！")

    X_data = data['X_data']
    valid_range = data['valid_range']
    t_ax = data['t_ax']
    Risk_h = data['Risk_h']
    H_h = data['H_h']
    W_h = data['W_h']
    Bias_h = data['Bias_h']
    Noise_h = data['Noise_h']

    alert_idx_rel = data['alert_idx_rel']
    alert_idx_rel = None if alert_idx_rel == -1 else int(alert_idx_rel)

    drift_start_idx = int(data['drift_start_idx'])
    drift_end_idx = int(data['drift_end_idx'])
    drift_start_time = float(data['drift_start_time'])
    drift_end_time = float(data['drift_end_time'])

    t_full_F = data['t_full_F']
    raw_true_F = data['raw_true_F']
    pred_fail_F = data['pred_fail_F']
    t_fixed_F = data['t_fixed_F']
    pred_fixed_F = data['pred_fixed_F']

    generate_lorenz_unified_figure(
        X_data, valid_range, t_ax, Risk_h, H_h, W_h, Bias_h, Noise_h,
        alert_idx_rel, drift_start_idx, drift_end_idx, drift_start_time, drift_end_time,
        t_full_F, raw_true_F, pred_fail_F, t_fixed_F, pred_fixed_F
    )
