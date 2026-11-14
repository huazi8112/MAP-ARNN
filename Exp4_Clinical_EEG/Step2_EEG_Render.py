"""
Step 2: Clinical EEG Render Engine (Ultimate Publication SOP Version)
【统一顶级标准】：全局 Seaborn 字体防御 + 剔除 LaTeX 引擎 + tight_layout 切边双轨输出。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# =========================================================================
# 1. 全局学术出版风格设置 (前置防御 + 纯净原生字体)
# =========================================================================
# 必须先调用 seaborn，防止其偷偷覆盖全局字体
sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.5})

plt.style.use('default')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['axes.linewidth'] = 1.5

plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 14

C_TRACE = '#2d3436'
C_BLUE_FILL = '#3498db'
C_RED_FILL = '#e74c3c'
C_SAFE_GREEN = '#2ecc71'
C_ALERT_BG = '#fadbd8'


def render_eeg_publication():
    print(">>> 正在加载 EEG 固化数据并渲染综合大图...")
    try:
        data = np.load('eeg_frozen_data.npz')
    except FileNotFoundError:
        raise Exception("找不到 eeg_frozen_data.npz，请先运行 Step1_EEG_Compute.py！")

    X_raw_ch0 = data['X_raw_ch0']
    Risk_h = data['Risk_h']
    LPE_smooth_h = data['LPE_smooth_h']
    Bias_h = data['Bias_h']
    OFFSET_SEC = float(data['OFFSET_SEC'])
    SEIZURE_TIME = float(data['SEIZURE_TIME'])
    FS = int(data['FS'])
    DT = float(data['DT'])
    step_size = int(data['step_size'])
    SMART_SQUELCH_LPE = float(data['SMART_SQUELCH_LPE'])

    total_steps = len(Risk_h)
    time_array = np.linspace(OFFSET_SEC, OFFSET_SEC + total_steps * step_size * DT, total_steps)
    rel_time = time_array - SEIZURE_TIME

    mask = (rel_time > -140) & (rel_time < 25)
    if not np.any(mask): mask = np.ones_like(rel_time, dtype=bool)

    t_plot = rel_time[mask]
    if len(t_plot) < 2: return

    def cut(d_list):
        d_arr = np.array(d_list)
        if len(d_arr) != total_steps:
            d_arr = np.interp(np.linspace(0, 1, total_steps), np.linspace(0, 1, len(d_arr)), d_arr)
        return d_arr[mask]

    risk_data = cut(Risk_h)
    lpe_data = cut(LPE_smooth_h)
    bias_data = cut(Bias_h)

    s_idx = max(0, int((t_plot[0] + SEIZURE_TIME - OFFSET_SEC) * FS))
    e_idx = min(len(X_raw_ch0), int((t_plot[-1] + SEIZURE_TIME - OFFSET_SEC) * FS))

    raw_seg = X_raw_ch0[s_idx:e_idx]
    if np.max(np.abs(raw_seg)) < 0.1:
        raw_seg = raw_seg * 1e6

    t_raw = np.linspace(t_plot[0], t_plot[-1], len(raw_seg))

    # --- 开始绘制 ---
    fig = plt.figure(figsize=(14, 12), dpi=300)
    # 【极致优化 1】：将 hspace 从 0.35 压缩到 0.2，形成紧密的 Strip Chart 视觉联动
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.2, 1, 0.6], hspace=0.2)

    # =============== Panel A: Clinical Trace ===============
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(t_raw, raw_seg, color=C_TRACE, lw=0.5, alpha=0.9)

    first_alarm_idx = np.where(risk_data > 0.85)[0]
    alarm_t = t_plot[first_alarm_idx[0]] if len(first_alarm_idx) > 0 else -10

    zoom_span = 5
    zoom_start, zoom_end = alarm_t - zoom_span, alarm_t + zoom_span
    axins = inset_axes(ax0, width="30%", height="40%", loc='upper left',
                       bbox_to_anchor=(0.03, -0.05, 1, 1), bbox_transform=ax0.transAxes)
    zoom_mask = (t_raw >= zoom_start) & (t_raw <= zoom_end)
    axins.plot(t_raw[zoom_mask], raw_seg[zoom_mask], color='#2980b9', lw=1.0)
    axins.set_xlim(zoom_start, zoom_end)
    axins.set_xticks([])
    axins.set_yticks([])
    axins.set_title("Pre-ictal Micro-oscillations", fontsize=14, fontweight='bold', color='#2980b9')
    mark_inset(ax0, axins, loc1=3, loc2=4, fc="none", ec="black", lw=1.0, alpha=0.5)

    ax0.axvline(0, color=C_RED_FILL, linestyle='-', linewidth=2.5, alpha=0.7)

    y_max = np.max(raw_seg)
    ax0.set_ylim(-y_max * 1.1, y_max * 1.3)
    ax0.text(1, y_max * 1.05, "Seizure Onset", color=C_RED_FILL, fontsize=15, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))

    ax0.set_xlim(t_plot[0], t_plot[-1])

    # 【纯净字体替换】：剔除 $\mu V$
    ax0.set_ylabel("EEG (μV)", fontweight='bold')

    ax0.set_title("A. Continuous EEG Monitoring", loc='left', fontweight='bold', pad=10)

    ax0.tick_params(axis='x', labelbottom=False)
    ax0.spines['bottom'].set_visible(False)
    ax0.spines['right'].set_visible(False)
    ax0.spines['top'].set_visible(False)

    # =============== Panel B: Mirrored Evidence ===============
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.fill_between(t_plot, 0, lpe_data, color=C_BLUE_FILL, alpha=0.8, label='Signal Energy')

    scale_factor = np.max(lpe_data) / (np.max(bias_data) + 1e-9)
    bias_visual = -bias_data * scale_factor * 0.8
    ax1.fill_between(t_plot, 0, bias_visual, color=C_RED_FILL, alpha=0.8, label='Structural Bias')

    ax1.axhline(0, color='black', lw=1.5)
    ax1.axhline(SMART_SQUELCH_LPE, color='#95a5a6', linestyle='--', lw=2.0)
    ax1.text(t_plot[0], SMART_SQUELCH_LPE + 0.2, " Adaptive Gate", color='#7f8c8d', fontweight='bold', fontsize=13)

    peak_idx = np.argmax(lpe_data)
    ax1.text(t_plot[peak_idx], lpe_data[peak_idx] * 1.05, "Energy Surge", color=C_BLUE_FILL,
             fontweight='bold', fontsize=14, ha='center', va='bottom',
             bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

    ax1.text(t_plot[peak_idx], bias_visual[peak_idx] * 1.05, "Structure Drift", color=C_RED_FILL,
             fontweight='bold', fontsize=14, ha='center', va='top',
             bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

    # 为了给上浮的文字留出空间，将 Y 轴上限稍微放大
    ax1.set_ylim(np.min(bias_visual) * 1.2, np.max(lpe_data) * 1.4)

    ax1.set_ylabel("Evidence Magnitude", fontweight='bold')
    ax1.set_yticks([])
    ax1.set_title("B. Dual-Channel Evidence (Symmetry Breaking)", loc='left', fontweight='bold', pad=10)
    ax1.axvline(0, color=C_RED_FILL, linestyle='-', linewidth=2.0, alpha=0.3)

    ax1.tick_params(axis='x', labelbottom=False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)

    # =============== Panel C: Clinical Status Timeline ===============
    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    status_curve = np.zeros_like(risk_data)
    status_curve[risk_data > 0.85] = 1.0

    ax2.fill_between(t_plot, 0, 1, where=(status_curve == 0), color='#e8f5e9', alpha=1.0)
    ax2.fill_between(t_plot, 0, 1, where=(status_curve == 1), color='#ffebee', alpha=1.0)
    ax2.step(t_plot, status_curve, where='post', color='#2d3436', lw=3.0)

    if len(first_alarm_idx) > 0:
        warn_mid = (alarm_t + t_plot[-1]) / 2 if alarm_t >= 0 else (alarm_t + 0) / 2
        if alarm_t < 0:
            label_text, time_text = "CLINICAL WARNING\n(Pre-ictal)", f"Lead Time: {abs(alarm_t):.1f}s"
            arrow_color, status_color = 'black', '#c62828'
        else:
            label_text, time_text = "SEIZURE DETECTED\n(Ictal Phase)", f"Detection Delay: {abs(alarm_t):.1f}s"
            arrow_color, status_color = '#d63031', '#d63031'

        ax2.text(warn_mid, 0.5, label_text, ha='center', va='center', color=status_color, fontweight='bold',
                 fontsize=14,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.3'))

        ax2.annotate('', xy=(alarm_t, 1.05), xytext=(0, 1.05),
                     arrowprops=dict(arrowstyle='<->', color=arrow_color, lw=2.0), annotation_clip=False)
        ax2.text((alarm_t) / 2, 1.2, time_text, ha='center', color=arrow_color, fontweight='bold', fontsize=14)

        ax2.scatter([alarm_t], [0], color='#d63031', s=120, clip_on=False, zorder=10)

        # 【极致优化 2】：将 Trigger 移到状态框内部，彻底避开 X 轴刻度
        ax2.text(alarm_t + 1.0, 0.05, f"Trigger\nt={alarm_t:.1f}s", color='#d63031', ha='left', va='bottom',
                 fontweight='bold', fontsize=14,
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=0.2))
    else:
        ax2.text(0, 0.5, "NO DETECTION", ha='center', color='gray', fontweight='bold', fontsize=14)

    safe_mid = (t_plot[0] + alarm_t) / 2
    ax2.text(safe_mid, 0.5, "MONITORING PHASE\n(System Stable)", ha='center', va='center', color='#2e7d32',
             fontweight='bold', fontsize=14)
    ax2.axvline(0, color='#d63031', linestyle='-', linewidth=3.0)

    ax2.set_title("C. Clinical Status Timeline", loc='left', fontweight='bold', pad=10)
    ax2.set_yticks([])
    ax2.set_ylabel("System Status", fontweight='bold')
    ax2.set_xlabel("Time Relative to Seizure Onset (s)", fontweight='bold')
    ax2.set_ylim(0, 1)

    ax2.spines['left'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['bottom'].set_linewidth(1.5)

    # 强制让 A, B, C 三幅图的左侧 Y 轴标签绝对垂直对齐
    fig.align_ylabels([ax0, ax1, ax2])

    # 已删除原有的 subplots_adjust 手动边距设置

    save_dir = r"./output_figures"
    os.makedirs(save_dir, exist_ok=True)

    pdf_path = os.path.join(save_dir, "Figure4_Epilepsy_SOP.pdf")
    png_path = os.path.join(save_dir, "Figure4_Epilepsy_SOP.png")

    # 【终极魔法】：应用 bbox_inches='tight' 切除白边，同时输出 PDF 矢量原件和 PNG 高清预览版
    plt.savefig(pdf_path, format='pdf', dpi=600, transparent=False, bbox_inches='tight')
    plt.savefig(png_path, format='png', dpi=300, transparent=False, bbox_inches='tight')

    print(f"\n✅ EEG 终极自动裁边版已生成！\n文件保存至：\n - PDF原版: {pdf_path}\n - Word特供版: {png_path}\n")


if __name__ == '__main__':
    render_eeg_publication()
