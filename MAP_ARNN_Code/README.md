# Physics-Aware MAP-ARNN

**Official Code Implementation for the paper:** *"Physics-Aware MAP-ARNN: A Noise-Robust Early Warning Method for Critical Transitions in Complex Dynamical Systems"*

<p align="center">
  <img src="assets/framework.png" alt="MAP-ARNN Framework" width="85%">
</p>

---

## 1. System Requirements

* **Python** 3.8+ (Tested on Windows 11 / Linux)
* **Operating System**: Cross-platform support (Windows, Linux, macOS)
* **Required packages**: `torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `mne` (specifically for clinical EEG data processing).

*(Note: GPU acceleration via CUDA is optional but recommended for large-scale ARNN model tuning).*

---

## 2. Overview

**MAP-ARNN** is a robust computational framework designed for the early detection of critical transitions and structural drifts in dynamic systems. By integrating Bayesian maximum a posteriori (MAP) principles with Autoregressive Neural Networks (ARNN), the model accurately tracks topological deformations and provides highly reliable early warnings before catastrophic tipping points occur.

The pipeline integrates:
* Dynamic system simulation and real-world data preprocessing
* ARNN-based phase space tracking and dynamic feature extraction
* Multi-dimensional statistical indicator computation (incorporating LPE, Distribution Distance, Stray, Autocorrelation, and Structural Bias)
* Standardized Gated Fusion mechanism for adaptive risk assessment
* Decoupled high-fidelity visualization rendering

The framework is comprehensively validated on both simulated nonlinear dynamic systems and real-world clinical datasets. 

---

## 3. Repository Structure

To ensure high reproducibility and layout efficiency, all experiments adopt a strictly decoupled design pattern separating the "Compute Engine" and "Render Engine".

```text
MAP_ARNN_Code_Supplement/
│
├── data/                                 # Raw datasets (e.g., CHB-MIT clinical EEG .edf files)
│
├── Exp1_Lorenz_Topology/                 # Exp 1: Topological phase space evolution & warning
│   ├── Step1_Lorenz_Compute.py           
│   ├── Step2_Lorenz_Render.py            
│   └── output_figures/                   
│
├── Exp2_Brusselator_LimitCycle/          # Exp 2: Limit cycle drift & gated feature extraction
│   ├── Step1_Brusselator_Compute.py      
│   └── Step2_Brusselator_Render.py       
│
├── Exp3_Robustness_Benchmark/            # Exp 3: Multi-model SNR robustness & sensitivity
│   ├── original_compute.py
│   ├── run_strict.py                     # 100-seed repeated benchmark
│   ├── finish_strict.py                  # Statistics, confidence intervals and figure
│   └── render_original_style_CI.py       # Redraw Figure 4 from archived results
│
├── repeated_robustness/                  # Statistical testing utilities for Exp 3
│   └── analyze_hypotheses.py
│
├── Exp4_Clinical_EEG/                    # Exp 4: Real-world clinical EEG pre-ictal monitoring
│   ├── Step1_EEG_Compute.py              
│   └── Step2_EEG_Render.py               
│
└── Exp5_Ablation_Study/                  # Exp 5: Mechanism and multi-dimensional indicator ablation
    ├── run_ablation.py
    ├── run_paired_formal.py              # Paired 20-seed ablation experiment
    ├── paired_diagnostic.py
    └── render_ab_with_auc.py             # Redraw Figure 6
```

---

## 4. File Descriptions

### 4.1 Lorenz Topology Evolution (`Exp1_Lorenz_Topology/`)

| File | Description |
| :--- | :--- |
| `Step1_Lorenz_Compute.py` | Compute engine handling numerical integration, MAP-ARNN model training, and inference. Outputs `lorenz_frozen_data.npz`. |
| `Step2_Lorenz_Render.py` | Render engine that reads the frozen data to generate publication-ready 3D phase space and statistical metric visualizations. |

### 4.2 Brusselator Limit Cycle (`Exp2_Brusselator_LimitCycle/`)

| File | Description |
| :--- | :--- |
| `Step1_Brusselator_Compute.py` | Compute engine responsible for Brusselator dynamics simulation and standardized gated feature extraction. Outputs `brusselator_frozen_data.npz`. |
| `Step2_Brusselator_Render.py` | Render engine for generating the Indicator Activation Map and Gating Vector Evolution charts. |

### 4.3 Robustness Benchmark (`Exp3_Robustness_Benchmark/`)

| File | Description |
| :--- | :--- |
| `original_compute.py` | Original MAP-ARNN and baseline implementation used by the repeated benchmark. |
| `run_strict.py` | Runs the paired robustness and sensitivity benchmarks over 100 seeds (4001–4100) in ten resumable shards. |
| `finish_strict.py` | Calculates bootstrap confidence intervals and hypothesis tests and generates Figure 4 after all shards finish. |
| `render_original_style_CI.py` | Redraws Figure 4 directly from the archived 100-seed summaries and representative curves. |
| `all_raw.csv` and `summary_SD_CI.csv` | Archived run-level observations and uncertainty summaries. |
| `Table_S3a_100seeds.csv`–`Table_S3c_100seeds.csv` | Numerical results reported in Supplementary Note S3. |

### 4.4 Clinical EEG Monitoring (`Exp4_Clinical_EEG/`)

| File | Description |
| :--- | :--- |
| `Step1_EEG_Compute.py` | Processes real-world pediatric EEG data (`chb01_03.edf`), performing online learning and adaptive gated inference. Outputs `eeg_frozen_data.npz`. |
| `Step2_EEG_Render.py` | Render engine mapping the dual-channel evidence and clinical status timeline onto continuous EEG traces. |

### 4.5 Ablation Study (`Exp5_Ablation_Study/`)

| File | Description |
| :--- | :--- |
| `run_ablation.py` | Core indicator and architecture ablation implementation. |
| `paired_diagnostic.py` | Checks paired drift and no-drift inputs and the ablation evaluation alignment. |
| `run_paired_formal.py` | Runs the paired indicator and architecture ablations over seeds 6001–6020 at 5 dB. |
| `render_ab_with_auc.py` | Redraws Figure 6 from the archived results or from a regenerated result CSV. |

---

## 5. Execution Pipeline

For Experiments 1, 2, and 4, run the scripts in the following order:

```text
Step 1: Step1_[Experiment]_Compute.py  -> Executes training, inference, and indicator calculation.
        ↓
        [Generates Frozen Data]        -> Saves core metrics to .npz or .pkl files.
        ↓
Step 2: Step2_[Experiment]_Render.py   -> Loads frozen data and generates publication-ready figures.
        ↓
        [Outputs Figures]              -> Saves .pdf and .png files to the output_figures/ directory.
```

> **Note:** Ensure that `Step1` has successfully completed and the output frozen files are located in the working directory before executing `Step2`.

### Figure 4: 100-seed robustness and sensitivity benchmark

Redraw Figure 4 from the archived results:

```bash
python Exp3_Robustness_Benchmark/render_original_style_CI.py
```

To repeat the full experiment, run `run_strict.py` for shard numbers 0 through 9:

```bash
python Exp3_Robustness_Benchmark/run_strict.py --shard 0
# Repeat with --shard 1, 2, ..., 9.
python Exp3_Robustness_Benchmark/finish_strict.py
```

### Figure 6: paired ablation experiments

Redraw Figure 6 from the archived results:

```bash
python Exp5_Ablation_Study/render_ab_with_auc.py
```

Regenerate both ablation groups over the 20 paired seeds at 5 dB and redraw the figure:

```bash
python Exp5_Ablation_Study/run_paired_formal.py --shard 0 --shards 1 --seed-start 6001 --seed-count 20 --architecture-snr 5 --output regenerated_5db
python Exp5_Ablation_Study/render_ab_with_auc.py --results Exp5_Ablation_Study/regenerated_5db/raw_shard0.csv
```

---

## 6. Notes

* **Clinical Data Requirement**: Before running `Exp4_Clinical_EEG`, ensure the raw EDF data file (`chb01_03.edf`) is placed in the root `data/` directory.
* **Parameter Tuning**: Asymmetric recursive filter parameters are explicitly tuned per experiment to accommodate different system dynamics. For instance, the clinical epilepsy case utilizes 0.8 for arise and 0.05 for decay, whereas the ablation study utilizes 0.05 and 0.001. 
* The indicator system has been streamlined for an optimal signal-to-noise ratio; metrics found to be excessively noisy for early detection have been entirely removed.
* Each rendering script writes publication-ready figures within its corresponding experiment directory.
