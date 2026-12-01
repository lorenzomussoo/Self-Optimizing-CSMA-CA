# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-green.svg)](https://gymnasium.farama.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)

---

## 📌 Overview

Carrier Sense Multiple Access with Collision Avoidance (**CSMA/CA**) is the fundamental medium access control (MAC) protocol of the IEEE 802.11 (Wi-Fi) Distributed Coordination Function (DCF). Under dense or saturated traffic conditions, its standard **Binary Exponential Backoff (BEB)** mechanism suffers from heavy collision overhead, channel wastage, and short-term capture effects due to its uncoordinated, memoryless doubling of the Contention Window ($CW$).

This project provides an **autonomous Multi-Agent Reinforcement Learning (MARL)** and **Multi-Armed Bandit (MAB)** optimization suite operating over a unified IEEE 802.11 DCF MAC/PHY model (with discrete backoff sampled in $\{0, 1, \dots, CW-1\}$ and a $1{,}000$-slot transient warm-up discarded before steady-state accounting):
1. **IEEE 802.11 DCF Standard BEB (Heuristic Baseline):** Deterministic, memoryless doubling of $CW \in \{16, 32, 64, 128, 256, 512, 1024\}$ ($m = 6$ stages) on collision and reset to $CW_{\min}=16$ on ACK.
2. **Decentralized Stateless Multi-Armed Bandits (MAC-Layer ACK/Timeout Feedback):** Four canonical exploration-exploitation strategies (*Pure Greedy*, *Constant $\epsilon$-Greedy*, *Optimistic Initial Values*, and *Discounted UCB1*) evaluated across $n = 30$ random seeds (`42..71`) without channel history.
3. **Deep Q-Networks (IDQN with Parameter Sharing — V1 to V4):**
   * **V1 (Conservative RL):** Strongly suppresses collisions ($6.76\% \pm 0.12\%$ at $N=10$, 30 seeds; $S = 0.5106 \pm 0.0007$, fairness $0.9994 \pm 0.0001$), operating conservatively via wider backoffs (`25.47 pkt/1,000 σ`, `5,863 TX` over `49,000` event steps at `seed=42`).
   * **V2 (Aggressive RL):** Explores aggressive reward weighting; in the 30-seed steady-state evaluation at $N=10$ achieves $S = 0.5100 \pm 0.0008$ and $6.96\% \pm 0.13\%$ collisions (`25.70 pkt/1,000 σ`, `5,970 TX` / `6.40%` collisions at `seed=42`).
   * **V3 (History-Augmented RL):** Expanded 6D state space with channel history, reaching $S = 0.5187 \pm 0.0006$ and $16.02\% \pm 0.10\%$ collisions across 30 seeds (`25.94 pkt/1,000 σ`, `10,213 TX` / `15.98%` collisions at `seed=42`).
   * **V4 (Cooperative MARL & CS Freezing):** **The Balanced Pareto Operating Point.** Combines realistic carrier sense countdown freezing with cooperative/congestion-aware reward shaping, achieving **$0\text{ bytes}$** of inter-node signaling overhead, **$19.02\text{ KB}$** memory footprint, and **$55.35\,\mu\text{s}$** per-station inference latency. Across 30 seeds at $N=10$, V4 achieves **$S = 0.5230 \pm 0.0007$** and **$13.50\% \pm 0.12\%$** collisions (`26.25 pkt/1,000 σ`, `9,194 TX` and `13.08%` collisions at `seed=42`).
4. **Analytical Validation (Bianchi, 2000) & Hand-Worked 2-Node Trace:** Exact 2D Markov chain fixed-point solver ($m=6$), theoretical optimal channel capacity $S^* = 0.5391$, and step-by-step analytical MDP/Bellman verification (`tests/test_tiny_case_hand.py`).
5. **Scalability & Zero-Shot Generalization Stress-Testing:** Multi-density benchmark evaluating policies across $N \in [5, 10, 20, 30, 50]$ stations over $n = 30$ seeds under Zero-Shot transfer from $N=10$ and optional per-density retraining.
6. **30-Seed Validation (`scripts/experiments.py`):** Benchmarks against a static tuned baseline (`CW=64`) and Bianchi's oracle $S^*$, non-stationary traffic shifts ($N: 5 \to 25 \to 10$), $\gamma$ and $\varepsilon$ ablations, and behavioral vs. numerical convergence diagnostics.

---

## 📊 Performance Benchmarks & Analysis

### 1. Steady-State Multi-Seed Benchmark ($N = 10$, $n = 30$ Seeds, $50{,}000$ Slots: Mean $\pm$ 95% CI)

| Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Packet Delay Mean ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.5013 \pm 0.0005$ | $21.42\% \pm 0.08\%$ | $397.1 \pm 0.7$ | **$190.0$** / $1202.0$ | $0.9891 \pm 0.0021$ |
| **Bandit (Adaptive UCB1)** | $0.5184 \pm 0.0008$ | $16.42\% \pm 0.16\%$ | $385.4 \pm 0.6$ | $223.0$ / $1306.0$ | $0.9964 \pm 0.0006$ |
| **V1 (Conservative RL)** | $0.5106 \pm 0.0007$ | **$6.76\% \pm 0.12\%$** | $391.3 \pm 0.6$ | $374.0$ / **$804.0$** | $0.9994 \pm 0.0001$ |
| **V2 (Aggressive RL)** | $0.5100 \pm 0.0008$ | $6.96\% \pm 0.13\%$ | $391.7 \pm 0.6$ | $374.0$ / $808.0$ | $0.9994 \pm 0.0001$ |
| **V3 (RL + History)** | $0.5187 \pm 0.0006$ | $16.02\% \pm 0.10\%$ | $385.3 \pm 0.5$ | $322.0$ / $989.0$ | $0.9993 \pm 0.0001$ |
| **V4 (Cooperative MARL & CS Freezing)** | **$0.5230 \pm 0.0007$** | $13.50\% \pm 0.12\%$ | **$382.1 \pm 0.5$** | $354.0$ / $889.0$ | **$0.9995 \pm 0.0001$** |
| *Bianchi Analytical BEB (Theory, $m=6$)* | *0.5084* | *22.47%* | *---* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal $S^*$* | *0.5391* | *11.64% ($p^*=21.46\%$)* | *---* | *---* | *1.0000* |

> **95% CI Non-Overlap Test (BEB vs. DQN V4, $n=30$ Seeds):** Normalized Throughput $S$ ($0.5230 \pm 0.0007$ vs. $0.5013 \pm 0.0005$, $+4.3\%$), Collision Rate ($13.50\% \pm 0.12\%$ vs. $21.42\% \pm 0.08\%$, $-37.0\%$ relative), Mean Packet Delay ($382.1 \pm 0.5$ vs. $397.1 \pm 0.7$ slots, $-3.8\%$), and Jain's Fairness ($0.9995 \pm 0.0001$ vs. $0.9891 \pm 0.0021$, $+0.0104$) all show **statistically disjoint 95% confidence intervals** (`DIFFERENT`).

<p align="center">
  <img src="results/head_to_head_beb_vs_v4.png" alt="Head-to-Head Protocol Benchmark: BEB vs V4" width="950"/>
</p>

<p align="center">
  <img src="results/delay_cdf_comparison.png" alt="Empirical Packet Access Delay CDF (30 Seeds)" width="850"/>
</p>

### 2. Time-Normalized Multi-Objective Pareto Trade-Off ($N = 10$, Seed = 42, $50{,}000$ Slots)

Because each simulator step advances by a variable physical duration ($\sigma = 1$, $T_s = 30\sigma$, $T_c = 26\sigma$), raw packet totals over a fixed `49,000`-step steady-state budget reflect different total physical airtimes (`~487,900 σ` for BEB vs. `~350,200 σ` for V4). Normalizing by physical airtime via the **physical delivery rate** ($\text{pkt}/1{,}000\,\sigma = 50\cdot S$) removes this step-budget artifact: **V4** achieves the highest delivery rate (`26.25 pkt/1,000 σ`, `13.08%` collisions, $S = 0.5250$, fairness `0.9995`), strictly dominating `Baseline (BEB Standard)` (`25.00 pkt/1,000 σ`, `21.82%`, $S = 0.5001$), `Bandit (Adaptive UCB1)` (`25.94 pkt/1,000 σ`, `16.17%`, $S = 0.5188$), and `V3 (RL + History)` (`25.94 pkt/1,000 σ`, `15.98%`, $S = 0.5188$), while `V2 (Aggressive RL)` (`25.70 pkt/1,000 σ`, `6.40%`, $S = 0.5139$) defines the ultra-low-collision boundary of the empirical Pareto frontier.

<p align="center">
  <img src="results/pareto_front_v4.png" alt="Multi-Objective Pareto Frontier" width="850"/>
</p>

### 3. Stateless Multi-Armed Bandit Ablation ($N = 10$, Mean $\pm$ 95% CI over $n = 30$ Seeds)

| Protocol / Bandit Strategy | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (BEB Standard, $m=6$)** | $0.5013 \pm 0.0005$ | $21.42\% \pm 0.08\%$ | **$190.0$** / $1202.0$ | $0.9891 \pm 0.0021$ | Deterministic doubling ($16..1024$) |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4620 \pm 0.0091$ | $29.40\% \pm 1.73\%$ | $272.0$ / $1374.0$ | $0.7584 \pm 0.0308$ | $63.8\% / 25.7\% / 8.1\% / 2.4\%$ |
| **MAB: $\epsilon$-Greedy ($\epsilon=0.10$)** | $0.5000 \pm 0.0016$ | $21.39\% \pm 0.38\%$ | $227.0$ / $1379.0$ | $0.9713 \pm 0.0049$ | $46.5\% / 28.7\% / 16.2\% / 8.5\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4560 \pm 0.0089$ | $30.53\% \pm 1.67\%$ | $277.0$ / $1361.0$ | $0.7889 \pm 0.0254$ | $64.8\% / 25.9\% / 7.7\% / 1.6\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | $0.5184 \pm 0.0008$ | $16.42\% \pm 0.16\%$ | $223.0$ / $1306.0$ | $0.9964 \pm 0.0006$ | $32.6\% / 28.2\% / 22.4\% / 16.8\%$ |
| **DQN V4 (Context-Aware Cooperative)** | **$0.5230 \pm 0.0007$** | **$13.50\% \pm 0.12\%$** | $354.0$ / **$889.0$** | **$0.9995 \pm 0.0001$** | Context-conditioned on $H_5$ |

### 4. Scalability & Zero-Shot Generalization Stress-Test ($N = 5$ to $50$ Stations, $n = 30$ Seeds)

| Contending Stations ($N$) | Empirical BEB $m=6$ $S$ ($\text{CI}_{95}$) | Discounted UCB1 $S$ ($\text{CI}_{95}$) | **DQN V4 Zero-Shot $S$ ($\text{CI}_{95}$)** | V4 Collision Rate ($\text{CI}_{95}$) | V4 vs. BEB Fairness |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | **$0.5295 \pm 0.0007$** | $0.5234 \pm 0.0008$ | $0.5149 \pm 0.0007$ | **$6.15\% \pm 0.11\%$** | **0.9997** vs. 0.9971 |
| **10** | $0.5013 \pm 0.0005$ | $0.5184 \pm 0.0008$ | **$0.5230 \pm 0.0007$** | **$13.50\% \pm 0.12\%$** | **0.9995** vs. 0.9891 |
| **20** | $0.4690 \pm 0.0007$ | $0.4381 \pm 0.0011$ | **$0.4716 \pm 0.0008$** | **$26.93\% \pm 0.14\%$** | **0.9991** vs. 0.9769 |
| **30** | **$0.4483 \pm 0.0005$** | $0.3611 \pm 0.0010$ | $0.4022 \pm 0.0009$ | $39.76\% \pm 0.14\%$ | **0.9985** vs. 0.9676 |
| **50** | **$0.4199 \pm 0.0006$** | $0.2553 \pm 0.0007$ | $0.2454 \pm 0.0010$ | $65.03\% \pm 0.15\%$ | **0.9969** vs. 0.9511 |

> **Regime Analysis:** V4 Zero-Shot (trained at $N=10$) achieves the highest normalized throughput $S$ at $N=10$ ($0.5230$) and $N=20$ ($0.4716$), with lower collision rates than BEB up to $N=20$ ($6.15\%$, $13.50\%$, $26.93\%$) and consistently higher Jain's Fairness across all densities ($\ge 0.9969$). For $N \ge 30$ without retraining, standard BEB ($m=6$, up to $CW=1024$) achieves higher aggregate throughput because V4's discrete action head is capped at $CW_{\max}=128$ ($m=3$).

<p align="center">
  <img src="results/scalability_analysis.png" alt="Scalability Stress-Test" width="950"/>
</p>

### 5. 30-Seed Benchmarks (`benchmarks_30seeds.json`, $n = 30$ Seeds)

| Protocol / Policy | Stationary $N=10$ $S$ ($\text{CI}_{95}$) | Stationary $N=10$ Collision % ($\text{CI}_{95}$) | Non-Stationary ($5 \to 25 \to 10$) $S$ ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: |
| **Oracle: Bianchi Optimal Limit ($S^*$)** | `0.5391 ± 0.0000` | `11.64% ± 0.00%` | — |
| **Static Tuned Rule (`CW=64`)** | **`0.5232 ± 0.0009`** | **`13.48% ± 0.15%`** | `0.4823 ± 0.0008` |
| **Standard IEEE 802.11 BEB ($m=6$)** | `0.5012 ± 0.0007` | `21.44% ± 0.12%` | **`0.4925 ± 0.0007`** |
| **Stateless Bandit (Discounted UCB1)** | `0.5185 ± 0.0010` | `16.38% ± 0.22%` | `0.4639 ± 0.0011` |
| **DQN V4 (Context-Aware Cooperative MARL)** | `0.5227 ± 0.0009` | `13.56% ± 0.16%` | `0.4807 ± 0.0009` |

> **When RL Is Warranted:** At fixed, known $N=10$, a static tuned rule (`CW=64`) approaches Bianchi's ceiling ($S = 0.5232 \pm 0.0009$) alongside V4 ($0.5227 \pm 0.0009$). Under non-stationary traffic shifts ($N: 5 \to 25 \to 10$), context-aware V4 ($0.4807 \pm 0.0009$) outperforms stateless D-UCB1 ($0.4639 \pm 0.0011$), while reactive `Standard BEB (m=6)` reaches $0.4925 \pm 0.0007$ and `Static Tuned Rule (CW=64)` reaches $0.4823 \pm 0.0008$.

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
├── requirements.txt                 # Pinned dependencies
├── .gitignore                       # Git exclusion rules
├── main.py                          # Master unified interactive & CLI runner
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
│   └── dqn_csma_v4.pth              # V4 checkpoint (+ .json metadata)
│
├── results/                         # Generated publication plots and JSON metrics
│   ├── learning_curves_v*.png       # Training dynamics across V1-V4
│   ├── pareto_front_v4.png          # Multi-objective Pareto front
│   ├── head_to_head_beb_vs_v4.png   # 3-panel 30-seed 95% CI comparison: BEB vs. V4
│   ├── delay_cdf_comparison.png     # Empirical packet access delay CDF across 30 seeds
│   ├── scalability_analysis.png     # 3-panel 30-seed scalability curve across N stations
│   ├── non_stationary_adaptation.png # 30-seed non-stationary density shift (N: 5 -> 25 -> 10)
│   ├── epsilon_and_convergence_analysis.png # 30-seed exploration cost & behavioral vs. TD convergence
│   ├── final_run_log.txt            # Complete 13-step execution log (30 seeds & unit tests)
│   └── *.json                       # Exported benchmark & 30-seed metrics
│
├── docs/                            # Detailed academic documentation
│   ├── REPORT.md                    # Master academic report (methodology, 30-seed CI, critique)
│   ├── PROJECT_GUIDE.md             # Comprehensive Italian study & oral defense guide
│   └── Self_Optimizing_CSMA_CA_Presentation.pptx  # Slide deck
│
└── tests/                           # Automated unit testing suite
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
# Run everything sequentially in order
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

# Run the automated unit test suite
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
