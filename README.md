# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-green.svg)](https://gymnasium.farama.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)

**Authors:** Lorenzo Musso (2049518), Giulia Pietrangeli (2057291), Francesco Fratello (1985723) — Department of Computer Science, Sapienza University of Rome.

**Team contributions & AI tool disclosure:** Lorenzo Musso designed the Gymnasium MAC/PHY simulator (`csma_env.py`), Bianchi analytical solver, and end-to-end execution pipeline; Giulia Pietrangeli developed the Multi-Armed Bandit and parameter-shared DQN agents (V1–V4), reward shaping, and scalability/non-stationary benchmarks; Francesco Fratello designed the 30-seed statistical protocol, skew-aware latency/Pareto diagnostics, and automated unit tests (including the hand-worked $N=2$ MDP verification). Generative AI tools were used strictly as productivity aids for boilerplate unit tests, plotting scripts, and LaTeX formatting; all protocol modeling, experimental runs, and analytical verifications were authored and independently verified by the team.

---

## 📌 Overview

Carrier Sense Multiple Access with Collision Avoidance (**CSMA/CA**) is the fundamental medium access control (MAC) protocol of the IEEE 802.11 (Wi-Fi) Distributed Coordination Function (DCF). Under dense or saturated traffic conditions, its standard **Binary Exponential Backoff (BEB)** mechanism suffers from heavy collision overhead, channel wastage, and short-term capture effects due to its uncoordinated, memoryless doubling of the Contention Window ($CW$).

This project provides an **autonomous Multi-Agent Reinforcement Learning (MARL)** and **Multi-Armed Bandit (MAB)** optimization suite operating over a unified IEEE 802.11 DCF MAC/PHY model (with discrete backoff sampled in $\{0, 1, \dots, CW-1\}$ and a $1{,}000$-slot transient warm-up discarded before steady-state accounting):
1. **IEEE 802.11 DCF Standard BEB (Heuristic Baseline):** Deterministic, memoryless doubling of $CW \in \{16, 32, 64, 128, 256, 512, 1024\}$ ($m = 6$ stages) on collision and reset to $CW_{\min}=16$ on ACK.
2. **Decentralized Stateless Multi-Armed Bandits (MAC-Layer ACK/Timeout Feedback):** Four canonical exploration-exploitation strategies (*Pure Greedy*, *Constant $\epsilon$-Greedy*, *Optimistic Initial Values*, and *Discounted UCB1*) evaluated across $n = 30$ random seeds (`42..71`) without channel history.
3. **Deep Q-Networks (IDQN with Parameter Sharing — V1 to V4):**
   * **V1 (Conservative RL):** Symmetric reward shaping ($+1.0 / -1.0 / 0.0$) that achieves peak throughput at fixed $N=10$ ($S = 0.5140 \pm 0.0007$, $7.32\% \pm 0.13\%$ collisions, fairness $0.9995 \pm 0.0001$, `25.70 pkt/1,000 σ` across 30 seeds).
   * **V2 (Aggressive RL):** Unaligned $+10.0$ win incentive triggers a *Tragedy of the Commons* where nodes greedily pick $CW=16$, resulting in $33.45\% \pm 0.08\%$ collisions and $S = 0.4407 \pm 0.0005$ across 30 seeds (`22.04 pkt/1,000 σ`).
   * **V3 (History-Augmented RL):** Expanded 6D state space with channel history $H_5$ without cooperative rewards, mitigating collisions relative to V2 ($26.02\% \pm 0.11\%$, $S = 0.4782 \pm 0.0007$, `23.91 pkt/1,000 σ` across 30 seeds).
   * **V4 (Cooperative MARL & CS Freezing):** **The Balanced Pareto Operating Point.** Combines realistic DIFS-bounded carrier sense countdown freezing with cooperative/congestion-aware reward shaping, achieving **$0\text{ bytes}$** of inter-node signaling overhead, **$19.02\text{ KB}$** memory footprint, and **$66.1\,\mu\text{s}$** per-station CPU inference latency. Across 30 seeds at $N=10$, V4 achieves **$S = 0.5099 \pm 0.0007$** ($94.6\%$ of Bianchi's theoretical ceiling $S^* = 0.5391$) and cuts collisions by **$-67.8\%$** relative to BEB (**$6.86\% \pm 0.11\%$**, `25.50 pkt/1,000 σ`), while outperforming BEB across all dense networks ($N=20..50$) and winning non-stationary regime shifts ($N: 5 \to 25 \to 10$)---by converging to a constant $CW=128$ window.
4. **Analytical Validation (Bianchi, 2000) & Hand-Worked 2-Node Trace:** Exact 2D Markov chain fixed-point solver ($m=6$), theoretical optimal channel capacity $S^* = 0.5391$, and step-by-step analytical MDP/Bellman verification (`tests/test_tiny_case_hand.py`, `32/32` unit tests passing).
5. **Scalability & Zero-Shot Generalization Stress-Testing:** Multi-density benchmark evaluating policies across $N \in [5, 10, 20, 30, 50]$ stations over $n = 30$ seeds under Zero-Shot transfer from $N=10$ and optional per-density retraining.
6. **30-Seed Validation (`scripts/experiments.py`):** Benchmarks against a static tuned baseline (`CW=64`), structural ablations (`BEB Capped` $m=3$ and `Tabular Q-Learning` $224 \times 4$), and Bianchi's oracle $S^*$, non-stationary traffic shifts ($N: 5 \to 25 \to 10$), $\gamma$ and $\varepsilon$ ablations, and behavioral vs. numerical convergence diagnostics.

---

## 📊 Performance Benchmarks & Analysis

### 1. Steady-State Multi-Seed Benchmark ($N = 10$, $n = 30$ Seeds, $50{,}000$ Slots: Mean $\pm$ 95% CI)

| Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Packet Delay Mean ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.5017 \pm 0.0006$ | $21.31\% \pm 0.10\%$ | $397.4 \pm 0.6$ | **$157.0$** / $1213.0$ | $0.9890 \pm 0.0016$ |
| **Bandit (Adaptive UCB1)** | $0.5119 \pm 0.0009$ | $18.30\% \pm 0.19\%$ | $390.7 \pm 0.7$ | $229.0$ / $1306.0$ | $0.9969 \pm 0.0005$ |
| **V1 (Conservative RL)** | **$0.5140 \pm 0.0007$** | $7.32\% \pm 0.13\%$ | **$389.1 \pm 0.5$** | $385.0$ / **$746.0$** | **$0.9995 \pm 0.0001$** |
| **V2 (Aggressive RL)** | $0.4407 \pm 0.0005$ | $33.45\% \pm 0.08\%$ | $453.9 \pm 0.6$ | $247.0$ / $1308.0$ | $0.9976 \pm 0.0004$ |
| **V3 (RL + History)** | $0.4782 \pm 0.0007$ | $26.02\% \pm 0.11\%$ | $418.2 \pm 0.6$ | $347.0$ / $1069.0$ | **$0.9995 \pm 0.0001$** |
| **V4 (Cooperative MARL & CS Freezing)** | $0.5099 \pm 0.0007$ | **$6.86\% \pm 0.11\%$** | $392.2 \pm 0.5$ | $376.0$ / $804.0$ | **$0.9995 \pm 0.0001$** |
| *Bianchi Analytical BEB (Theory, $m=6$)* | *0.5084* | *22.47%* | *---* | *---* | *—* |
| *Bianchi Theoretical Optimal $S^*$* | *0.5391* | *11.64% ($p^*=21.45\%$)* | *---* | *---* | *—* |

> **95% CI Non-Overlap Test (BEB vs. DQN V4, $n=30$ Seeds):** Normalized Throughput $S$ ($0.5099 \pm 0.0007$ vs. $0.5017 \pm 0.0006$, $+1.65\%$), Collision Rate ($6.86\% \pm 0.11\%$ vs. $21.31\% \pm 0.10\%$, $-67.8\%$ relative), Mean Packet Delay ($392.2 \pm 0.5$ vs. $397.4 \pm 0.6$ slots, $-1.3\%$; P95 $= 804.0$ vs. $1213.0$), and Jain's Fairness ($0.9995 \pm 0.0001$ vs. $0.9890 \pm 0.0016$, $+0.0105$) all show **statistically disjoint 95% confidence intervals** (`DIFFERENT`).

<p align="center">
  <img src="results/head_to_head_beb_vs_v4.png" alt="Head-to-Head Protocol Benchmark: BEB vs V4" width="950"/>
</p>

<p align="center">
  <img src="results/delay_cdf_comparison.png" alt="Empirical Packet Access Delay CDF (30 Seeds)" width="850"/>
</p>

### 2. Time-Normalized Multi-Objective Pareto Trade-Off ($N = 10$, $n = 30$ Seeds $\pm 95\%$ CI)

Because each simulator step advances by a variable physical duration ($\sigma = 1$, $T_s = 30\sigma$, $T_c = 26\sigma$), raw packet totals over a fixed `49,000`-step steady-state budget reflect different total physical airtimes (`~477,000 σ` for BEB vs. `~229,000 σ` for V4 across the 30-seed benchmark). Normalizing by physical airtime via the **physical delivery rate** ($\text{pkt}/1{,}000\,\sigma = 50\cdot S$) removes this step-budget artifact: across the 30-seed benchmark, **V4** defines the ultra-low-collision boundary of the empirical Pareto frontier (`25.50 pkt/1,000 σ`, `6.86%` collisions; `25.56` / `6.81%` at `seed=42`), while **V1** defines the peak-throughput boundary (`25.70 pkt/1,000 σ`, `7.32%` collisions; `25.80` / `7.04%` at `seed=42`). Together they strictly dominate `Baseline (BEB Standard)` (`25.08 pkt/1,000 σ`, `21.31%`), `Bandit (Adaptive UCB1)` (`25.59 pkt/1,000 σ`, `18.30%`), `V3 (RL + History)` (`23.91 pkt/1,000 σ`, `26.02%`), and `V2 (Aggressive RL)` (`22.04 pkt/1,000 σ`, `33.45%`).

<p align="center">
  <img src="results/pareto_front_v4.png" alt="Multi-Objective Pareto Frontier" width="850"/>
</p>

### 3. Stateless Multi-Armed Bandit Ablation ($N = 10$, Mean $\pm$ 95% CI over $n = 30$ Seeds)

| Protocol / Bandit Strategy | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.5017 \pm 0.0006$ | $21.31\% \pm 0.10\%$ | **$157.0$** / $1213.0$ | $0.9890 \pm 0.0016$ | Deterministic doubling ($16..1024$) |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4461 \pm 0.0112$ | $32.30\% \pm 2.09\%$ | $297.0$ / $1375.0$ | $0.8131 \pm 0.0320$ | $67.3\% / 24.8\% / 6.9\% / 1.0\%$ |
| **MAB: $\epsilon$-Greedy ($\epsilon=0.10$)** | $0.4733 \pm 0.0025$ | $27.19\% \pm 0.51\%$ | $254.0$ / $1429.0$ | $0.9834 \pm 0.0030$ | $61.9\% / 24.8\% / 9.1\% / 4.2\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4505 \pm 0.0116$ | $31.49\% \pm 2.17\%$ | $283.0$ / $1363.0$ | $0.8070 \pm 0.0326$ | $67.7\% / 23.2\% / 7.6\% / 1.5\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | **$0.5119 \pm 0.0009$** | $18.30\% \pm 0.19\%$ | $229.0$ / $1306.0$ | $0.9969 \pm 0.0005$ | $37.6\% / 28.6\% / 20.7\% / 13.0\%$ |
| **DQN V4 (Cooperative MARL)** | $0.5099 \pm 0.0007$ | **$6.86\% \pm 0.11\%$** | $376.0$ / **$804.0$** | **$0.9995 \pm 0.0001$** | Constant $CW=128$ ($0/0/0/100$) |

<p align="center">
  <img src="results/bandit_comparison.png" alt="Stateless Multi-Armed Bandit Comparison vs. BEB and DQN V4 (30 Seeds)" width="950"/>
</p>

### 4. Scalability & Zero-Shot Generalization Stress-Test ($N = 5$ to $50$ Stations, $n = 30$ Seeds)

| Contending Stations ($N$) | Empirical BEB $m=6$ $S$ ($\text{CI}_{95}$) | Discounted UCB1 $S$ ($\text{CI}_{95}$) | **DQN V4 Zero-Shot $S$ ($\text{CI}_{95}$)** | V4 Collision Rate ($\text{CI}_{95}$) | V4 vs. BEB Fairness |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | **$0.5289 \pm 0.0005$** | $0.5264 \pm 0.0007$ | $0.4506 \pm 0.0008$ | **$3.17\% \pm 0.09\%$** | **0.9996** vs. 0.9973 |
| **10** | $0.5017 \pm 0.0006$ | **$0.5119 \pm 0.0009$** | $0.5099 \pm 0.0007$ | **$6.86\% \pm 0.11\%$** | **0.9995** vs. 0.9890 |
| **20** | $0.4706 \pm 0.0006$ | $0.3966 \pm 0.0012$ | **$0.5189 \pm 0.0006$** | **$14.12\% \pm 0.11\%$** | **0.9989** vs. 0.9753 |
| **30** | $0.4503 \pm 0.0005$ | $0.2905 \pm 0.0008$ | **$0.4984 \pm 0.0006$** | **$20.77\% \pm 0.10\%$** | **0.9984** vs. 0.9669 |
| **50** | $0.4221 \pm 0.0005$ | $0.1733 \pm 0.0005$ | **$0.4381 \pm 0.0005$** | **$33.22\% \pm 0.08\%$** | **0.9971** vs. 0.9510 |

> **Regime Analysis:** V4 Zero-Shot (trained solely at $N=10$) outperforms both BEB and D-UCB1 in throughput, collisions, and fairness across all medium-to-ultra-dense topologies ($N=20$: $+10.3\%$, $N=30$: $+10.7\%$, $N=50$: $+3.8\%$), while cutting collisions across every tested density and preserving near-perfect fairness ($\ge 0.9971$). The mechanism is the constant $CW=128$ window it converged to, which is well suited to dense networks---not context-aware adaptation. Two principled boundaries remain: low-load conservatism at $N=5$ ($S = 0.4506$) because the constant $CW=128$ over-defers at low load, and discrete action-cap saturation ($CW_{\max}=128$ vs. Bianchi's $CW^* \approx 389$) at $N=50$.

<p align="center">
  <img src="results/scalability_analysis.png" alt="Scalability Stress-Test" width="950"/>
</p>

### 5. 30-Seed Benchmarks (`benchmarks_30seeds.json`, $n = 30$ Seeds, 30,000-Slot Horizon)

| Protocol / Policy | Stationary $N=10$ $S$ ($\text{CI}_{95}$) | Stationary $N=10$ Collision % ($\text{CI}_{95}$) | Non-Stationary ($5 \to 25 \to 10$) $S$ ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: |
| **Oracle: Bianchi Optimal Limit ($S^*$)** | `0.5391` | `11.64%` | — |
| **Static Tuned Rule (`CW=64`)** | **`0.5236 ± 0.0012`** | `13.43% ± 0.20%` | `0.4830 ± 0.0008` |
| **Tabular Q-Learning ($224 \times 4$)** | `0.5220 ± 0.0009` | `9.39% ± 0.16%` | — |
| **Standard IEEE 802.11 BEB ($m=6$)** | `0.5018 ± 0.0008` | `21.29% ± 0.13%` | `0.4931 ± 0.0006` |
| **BEB Capped ($m=3$, $CW \le 128$)** | `0.4888 ± 0.0007` | `24.05% ± 0.10%` | — |
| **Stateless Bandit (Discounted UCB1)** | `0.5134 ± 0.0010` | `18.04% ± 0.22%` | `0.4343 ± 0.0013` |
| **DQN V4 (Cooperative MARL)** | `0.5099 ± 0.0007` | **`6.87% ± 0.12%`** | **`0.4985 ± 0.0008`** |

> **Horizon note:** this table uses a 30,000-slot horizon, while §1 uses the 50,000-slot benchmark. The three rows shared with §1 agree within 0.0016 in $S$ and 0.26 percentage points in collisions (D-UCB1 row; BEB and V4 agree within 0.0001 / 0.02 percentage points).

> **When RL Is Warranted:** At fixed, known $N=10$, a static tuned rule (`CW=64`, $S = 0.5236 \pm 0.0012$) or exact `Tabular Q-Learning` ($S = 0.5220 \pm 0.0009$) maximizes raw throughput, whereas V4 halves collisions ($6.87\% \pm 0.12\%$). Under non-stationary traffic surges ($N: 5 \to 25 \to 10$), **V4 takes 1st place overall ($S = 0.4985 \pm 0.0008$)**, outperforming BEB ($0.4931 \pm 0.0006$), static `CW=64` ($0.4830 \pm 0.0008$), and stateless D-UCB1 ($0.4343 \pm 0.0013$)---not by adapting (its action is the constant $CW=128$ in every state), but because that constant is robust across densities while $CW=64$ is tuned for $N=10$ alone.

<p align="center">
  <img src="results/non_stationary_adaptation.png" alt="Non-Stationary Traffic Adaptation (30 Seeds)" width="950"/>
</p>

<p align="center">
  <img src="results/epsilon_and_convergence_analysis.png" alt="Exploration Cost and Behavioral vs Numerical Convergence" width="950"/>
</p>

---

## 🗂️ Project Structure

```text
Self-Optimizing CSMA-CA/
├── README.md                        # Primary documentation & quickstart
├── LICENSE.txt                      # MIT License
├── pyproject.toml                   # Modern package configuration & metadata
├── requirements.txt                 # Dependencies (lower bounds, not pinned)
├── .gitignore                       # Git exclusion rules
├── main.py                          # Master unified interactive & CLI runner (13-step pipeline)
│
├── src/
│   └── csma_rl/                     # Core modular package
│       ├── __init__.py              # Package exports
│       ├── envs/                    # Gymnasium network environments
│       │   ├── __init__.py
│       │   └── csma_env.py          # Unified IEEE 802.11 DCF CSMAEnv (V1-V4 + dynamic N + delays)
│       ├── agents/                  # Protocol and learning agents
│       │   ├── __init__.py
│       │   ├── baseline.py          # Standard IEEE 802.11 BEB heuristic agent (CW 16..1024, m=6)
│       │   ├── mab_agent.py         # Stateless MABs: Greedy, Eps-Greedy, Optimistic, D-UCB1
│       │   └── dqn_agent.py         # Deep Q-Network with parameter sharing & multi-device
│       └── utils/                   # Utilities and helper modules
│           ├── __init__.py
│           ├── metrics.py           # Bianchi (2000) solver, Jain's fairness, airtime metrics
│           ├── stats.py             # 95% confidence intervals, CI overlap tests, skewed quantiles
│           ├── plotting.py          # High-DPI Pareto and learning curve visualizers
│           └── config.py            # Centralized physical layer timing & hyperparameters
│
├── scripts/                         # Command-line execution scripts
│   ├── run_baseline.py              # Standalone standard BEB simulation runner
│   ├── train.py                     # Unified CLI training script (v1, v2, v3, v4)
│   ├── evaluate.py                  # Comparative benchmark evaluator with Bianchi bounds
│   ├── plot_pareto.py               # Script to generate Pareto frontier analysis plots
│   ├── plot_head_to_head.py         # 30-seed 95% CI benchmark, BEB vs. V4 plot & Delay CDF
│   ├── scalability.py               # 30-seed scalability and zero-shot stress-test (N=5..50)
│   ├── compare_bandits.py           # 30-seed MAB ablation & CW action distribution script
│   ├── rl_metrics.py                # RL-specific protocol evaluation (t*, overhead, sensitivity)
│   └── experiments.py               # 30-seed benchmarks (gamma/eps, non-stationary, CW=64 & S*)
│
├── models/                          # Pre-trained neural network checkpoints & metadata
│   ├── dqn_csma.pth                 # V1 checkpoint (+ .json metadata)
│   ├── dqn_csma_v2.pth              # V2 checkpoint (+ .json metadata)
│   ├── dqn_csma_v3.pth              # V3 checkpoint (+ .json metadata)
│   ├── dqn_csma_v4.pth              # V4 checkpoint (+ .json metadata)
│   └── dqn_csma_v4_multidensity.pth # V4 multi-density checkpoint (+ .json metadata)
│
├── results/                         # Generated publication plots and JSON metrics
│   ├── learning_curves_v*.png       # Training dynamics across V1-V4
│   ├── pareto_front_v4.png          # Multi-objective Pareto front
│   ├── head_to_head_beb_vs_v4.png   # 3-panel 30-seed 95% CI comparison: BEB vs. V4
│   ├── delay_cdf_comparison.png     # Empirical packet access delay CDF across 30 seeds
│   ├── bandit_comparison.png        # 30-seed MAB CW distribution & scalability comparison
│   ├── scalability_analysis.png     # 3-panel 30-seed scalability curve across N stations
│   ├── non_stationary_adaptation.png # 30-seed non-stationary density shift (N: 5 -> 25 -> 10)
│   ├── epsilon_and_convergence_analysis.png # 30-seed exploration cost & behavioral vs. TD convergence
│   ├── final_run_log.txt            # Complete 13-step execution log (30 seeds & 32/32 unit tests)
│   └── *.json                       # Exported benchmark & 30-seed metrics
│
├── docs/                            # Detailed academic documentation
│   ├── Self_Optimizing_CSMA_CA.pdf  # Compiled LaTeX report
│   ├── PROJECT_GUIDE.md             # Comprehensive Italian study & oral defense guide
│   └── Self-Optimizing CSMA-CA Presentation.pdf  # Slide deck
│
└── tests/                           # Automated unit testing suite (32/32 passing)
    ├── __init__.py
    ├── test_metrics.py              # Validation of Jain's fairness and Bianchi analytical solvers
    ├── test_envs.py                 # Gymnasium reset/step and carrier sense freezing tests
    ├── test_agents.py               # Baseline BEB mapping, 4 MAB strategies, and DQN tests
    └── test_tiny_case_hand.py       # Hand-worked 2-node MDP & Bellman update analytical tests
```

## ⚡ Quickstart & Installation

### 1. Prerequisites & Environment Setup

Install dependencies in your active Python or Conda environment:

```bash
pip install -r requirements.txt
```

### 2. Execution Modes (Interactive & CLI)

#### Option A: Interactive Menu (Recommended)

Launch `main.py` without arguments:

```bash
python main.py
```

#### Option B: Direct CLI Commands

```bash
# Run everything sequentially in order (13-step pipeline)
python main.py --all

# Run Method 4 (Cooperative MARL & CS Freezing)
python main.py --run 4

# Run 30-seed 95% CI statistical benchmark across all models, BEB vs. V4 plot & Delay CDF
python main.py --head-to-head

# Run 30-seed 95% CI comparison of all 4 Multi-Armed Bandit strategies
python main.py --bandits

# Run 30-seed Scalability Benchmark (Zero-Shot across N=[5, 10, 20, 30, 50])
python main.py --scalability

# Run Scalability Benchmark with dedicated retraining per density N
python main.py --scalability --retrain

# Run RL-specific protocol evaluation (convergence time, exploration cost, overhead, sensitivity)
python main.py --rl-metrics

# Run 30-seed benchmarks (gamma/epsilon ablations, non-stationary shift, CW=64 & S*)
python main.py --experiments

# Print comparative benchmark table with Bianchi analytical bounds
python main.py --evaluate

# Generate high-resolution Pareto frontier plots
python main.py --plot

# Run the automated unit test suite (32/32 passing)
python main.py --test
```

## 🔬 Scientific Methodology & IEEE 802.11 PHY Model

### Physical Airtime Accounting

Channel time is accounted following standard IEEE 802.11 DCF parameters:

- **Idle backoff slot duration:** $\sigma = 1.0$ (e.g. $9\,\mu\text{s}$)
- **Useful data payload duration:** $T_{\text{payload}} = 20.0$ slots
- **Successful transmission slot duration:** $T_s = 30.0$ slots ($\text{DIFS} + \text{Data} + \text{SIFS} + \text{ACK}$)
- **Collision slot duration:** $T_c = 26.0$ slots ($\text{DIFS} + \text{Data} + \text{ACK Timeout}$)

The **Normalized Physical Throughput** $S$ is computed as:

$$S = \frac{\sum T_{\text{payload}}}{T_{\text{total}}}$$

### Bianchi (2000) Analytical Validation

The framework includes an analytical solver for Bianchi's non-linear 2D Markov chain model:

$$\tau(p) = \frac{2(1-2p)}{(1-2p)(W+1) + pW(1-(2p)^m)}, \quad p = 1 - (1 - \tau)^{N-1}$$

The fixed point is solved via bisection, validating empirical baseline results against theoretical predictions ($S = 0.5084$ and $22.47\%$ collision probability for $N=10$, $W=16$, $m=6$).

## 📜 License & Citation

Distributed under the MIT License. Developed for the Autonomous Networking MSc course at Sapienza University of Rome.