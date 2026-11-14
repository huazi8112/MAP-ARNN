"""
Step 2: Brusselator Render Engine (Ultimate Publication SOP Version)
【终极视觉修复版】：
1. 解决马赛克问题：启用 bicubic 双三次平滑插值算法。
2. 解决彩条丢失与对齐问题：启用 Nested GridSpec 嵌套网格架构，实现数学级绝对右对齐。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import seaborn as sns
from scipy.ndimage import gaussian_filter1d
import warnings

warnings.filterwarnings("ignore")

# =========================================================================
# 1. 全局学术出版风格设置
# =========================================================================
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


def visualize_brusselator_publication(Y_raw_vis, valid_range, t_ax, Risk_h, Contrib_h, Bias_h, Gates_h,
                                      drift_start_idx, drift_end_idx, DT):
    colors_dict = {'LPE': '#4c72b0', 'Dist': '#dd8452', 'Stray': '#55a868', 'AC': '#8172b3', 'Bias': '#c44e52'}
    labels_list = ['LPE', 'Dist', 'Stray', 'AC', 'Bias']
    palette = [colors_dict[l] for l in labels_list]

    plot_len = len(valid_range)
    risk_plot = np.array(Risk_h)[-plot_len:]
    bias_plot = np.array(Bias_h)[-plot_len:]
    gates_data = np.array(Gates_h)[-plot_len:]
    contrib_data = np.array(Contrib_h)[-plot_len:]
    contrib_smooth_stack = gaussian_filter1d(contrib_data, sigma=5, axis=0)

    drift_t = drift_start_idx * DT

    # --- 2. 嵌套网格架构 (Nested GridSpec) ---
    print(">>> 正在渲染平滑高清大图...")
    fig = plt.figure(figsize=(16, 14), dpi=300)

    # 外层大网格：划分 4 行
    gs_main = gridspec.GridSpec(4, 1, height_ratios=[1, 0.6, 0.8, 1.2], hspace=0.35)

    # 内部网格 Row 1: 划分 3 列
    gs_row1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[0], wspace=0.3)

    # 【核心对齐算法】：Row 2, 3, 4 使用绝对相同的列比例 (主图 1 : 侧边槽 0.018)
    # 这样可以保证下面三幅长图的左右边缘在物理上完全锁定对齐
    gs_row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[1], width_ratios=[1, 0.018], wspace=0.02)
    gs_row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[2], width_ratios=[1, 0.018], wspace=0.02)
    gs_row4 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[3], width_ratios=[1, 0.018], wspace=0.02)

    # ================= ROW 1: Phase Space Density =================
    idx_drift_start = int(drift_start_idx - valid_range[0])
    idx_drift_end = int(drift_end_idx - valid_range[0])
    win1_start, win1_end = max(0, idx_drift_start - 1000), max(0, idx_drift_start - 200)
    win2_start, win2_end = idx_drift_start, idx_drift_start + 800
    win3_start, win3_end = idx_drift_end - 800, idx_drift_end

    snapshots = [
        (win1_start, win1_end, "A1. Stable State (Density)", "Blues"),
        (win2_start, win2_end, "A2. Transition Phase", "Oranges"),
        (win3_start, win3_end, "A3. Drifted Attractor", "Reds")
    ]
    u, v = Y_raw_vis[valid_range, 0], Y_raw_vis[valid_range, 1]

    for i, (start, end, title, cmap_name) in enumerate(snapshots):
        ax = fig.add_subplot(gs_row1[i])
        if start < 0 or end > len(u) or start >= end: continue
        sub_u, sub_v = u[start:end], v[start:end]
        try:
            sns.kdeplot(x=sub_u, y=sub_v, ax=ax, cmap=cmap_name, fill=True, levels=10, alpha=0.8, thresh=0.05)
            sns.kdeplot(x=sub_u, y=sub_v, ax=ax, color='black', levels=10, linewidths=0.5, alpha=0.3)
        except:
            ax.plot(sub_u, sub_v, color=colors_dict['Bias'], alpha=0.5)

        ax.set_title(title, fontweight='bold', loc='left')
        ax.set_xlabel("State u", fontweight='bold')
        ax.set_ylabel("State v" if i == 0 else "", fontweight='bold')

        ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(4))

        ax.grid(True, linestyle=':', alpha=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # ================= ROW 2: Indicator Heatmap =================
    ax_heat = fig.add_subplot(gs_row2[0])
    cax_heat = fig.add_subplot(gs_row2[1])  # 专用彩条槽位

    contrib_smooth_heat = gaussian_filter1d(contrib_data.T, sigma=2, axis=1)

    # 【画质修复】：加入 interpolation='bicubic' 彻底消灭马赛克；使用原生 'magma' 确保彩条不为空
    im = ax_heat.imshow(contrib_smooth_heat, aspect='auto', cmap='magma',
                        extent=[t_ax.min(), t_ax.max(), 0, 5], origin='lower', vmin=0,
                        vmax=np.percentile(contrib_smooth_heat, 99),
                        interpolation='bicubic')

    ax_heat.set_ylim(0, 5)
    ax_heat.set_yticks([0.5, 1.5, 2.5, 3.5, 4.5])
    ax_heat.set_yticklabels(labels_list, fontweight='bold')
    ax_heat.axvline(drift_t, color='white', linestyle='--', linewidth=2.5, alpha=0.9)
    ax_heat.text(drift_t + 2, 4.0, "Drift Onset", color='white', fontweight='bold', fontsize=15)
    ax_heat.set_title("B. Indicator Activation Map", fontweight='bold', loc='left')
    ax_heat.tick_params(labelbottom=False)

    # 彩条安全挂载
    cbar = plt.colorbar(im, cax=cax_heat)
    cbar.set_label('Intensity', fontname='Times New Roman', fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=14)

    # ================= ROW 3: Logical Interlock & Gating Evolution =================
    ax_gate = fig.add_subplot(gs_row3[0], sharex=ax_heat)
    ax_gate.axvspan(drift_start_idx * DT, drift_end_idx * DT, color='#fcfcfc', alpha=1.0, zorder=0)

    lpe_gate_line = ax_gate.plot(t_ax, gates_data[:, 0], color=colors_dict['LPE'], linewidth=3.0,
                                 label='LPE Gate (Lock Status)')
    ax_gate.set_ylabel("LPE Gate Status\n(0=Locked, 1=Unlocked)", color=colors_dict['LPE'], fontweight='bold')
    ax_gate.tick_params(axis='y', labelcolor=colors_dict['LPE'])
    ax_gate.set_ylim(-0.05, 1.1)

    ax_bias = ax_gate.twinx()
    bias_smooth = gaussian_filter1d(bias_plot, sigma=5)
    bias_line = ax_bias.plot(t_ax, bias_smooth, color=colors_dict['Bias'], linewidth=2.5, linestyle='--', alpha=0.9,
                             label='Structural Bias (Trigger)')
    ax_bias.set_ylabel("Bias Activation Score", color=colors_dict['Bias'], fontweight='bold')
    ax_bias.tick_params(axis='y', labelcolor=colors_dict['Bias'])

    ax_gate.text(drift_t - 15, 0.45, "LPE Suppressed\n(Phase Wander)", color='#444444', fontweight='bold',
                 alpha=0.95, ha='center', va='center', fontsize=14,
                 bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', boxstyle='round,pad=0.4'))
    ax_gate.axvline(drift_t, color='gray', linestyle=':', linewidth=2.0)

    ax_gate.set_title("C. Logical Interlock: Gating Vector Evolution", fontweight='bold', loc='left')
    ax_gate.spines['top'].set_visible(False)
    ax_bias.spines['top'].set_visible(False)

    ax_gate.tick_params(labelbottom=False)

    lns = lpe_gate_line + bias_line
    labs = [l.get_label() for l in lns]
    ax_gate.legend(lns, labs, loc='upper left', frameon=True, facecolor='white', edgecolor='#cccccc',
                   bbox_to_anchor=(0.015, 0.96))

    # ================= ROW 4: Stacked Area Chart =================
    ax_stack = fig.add_subplot(gs_row4[0], sharex=ax_heat)
    ax_stack.axvspan(drift_start_idx * DT, drift_end_idx * DT, color='#f7f7f7', alpha=1.0, zorder=0)

    ax_stack.stackplot(t_ax, contrib_smooth_stack.T, labels=labels_list, colors=palette, alpha=0.85)

    ax_risk = ax_stack.twinx()
    ax_risk.plot(t_ax, risk_plot, color='black', linewidth=3.0, label='Risk Probability')
    ax_risk.axhline(0.85, color='black', linestyle=':', linewidth=2.0)

    alert_t = None
    for t_val, r in zip(t_ax, risk_plot):
        if r > 0.85:
            alert_t = t_val
            break

    if alert_t:
        ax_stack.axvline(alert_t, color='#d62728', linestyle='--', linewidth=2.5)
        ax_risk.text(alert_t + 2, 0.6, f"Early Warning\nLatency: {alert_t - drift_t:.2f}s",
                     color='#d62728', fontweight='bold', fontsize=14,
                     bbox=dict(facecolor='white', edgecolor='#d62728', alpha=0.9, boxstyle='round,pad=0.4'))

    ax_stack.set_title("D. Risk Decomposition (Stacked Contribution)", fontweight='bold', loc='left')
    ax_stack.set_xlabel("Time (s)", fontweight='bold')
    ax_stack.set_ylabel("Cumulative Anomaly Score", fontweight='bold')
    ax_risk.set_ylabel("Risk Probability", color='black', fontweight='bold')
    ax_risk.set_ylim(0, 1.1)

    lines, labels = ax_stack.get_legend_handles_labels()
    ax_stack.legend(lines, labels, loc='upper left', ncol=5, frameon=False)

    ax_stack.set_xlim(t_ax.min(), t_ax.max())
    ax_stack.spines['top'].set_visible(False)
    ax_risk.spines['top'].set_visible(False)

    # 强制让图 B, C, D 的 Y 轴标签在左侧完全垂直对齐
    fig.align_ylabels([ax_heat, ax_gate, ax_stack])

    # --- 5. 自动导出图片 ---
    save_dir = r"./output_figures"
    os.makedirs(save_dir, exist_ok=True)

    pdf_path = os.path.join(save_dir, "Figure3_Brusselator_SOP.pdf")
    png_path = os.path.join(save_dir, "Figure3_Brusselator_SOP.png")

    plt.savefig(pdf_path, format='pdf', dpi=600, transparent=False, bbox_inches='tight')
    plt.savefig(png_path, format='png', dpi=300, transparent=False, bbox_inches='tight')

    print(f"\n✅ 极致平滑对齐版已生成！\n文件保存至：\n - {pdf_path}\n - {png_path}\n")


if __name__ == '__main__':
    print(">>> 正在加载 Brusselator 固化数据...")
    try:
        data = np.load('brusselator_frozen_data.npz')
    except FileNotFoundError:
        raise Exception("找不到 brusselator_frozen_data.npz，请先运行 Step1_Brusselator_Compute.py！")

    visualize_brusselator_publication(
        data['Y_raw_vis'], data['valid_range'], data['t_ax'], data['Risk_h'], data['Contrib_h'],
        data['Bias_h'], data['Gates_h'], int(data['drift_start_idx']), int(data['drift_end_idx']), float(data['DT'])
    )
