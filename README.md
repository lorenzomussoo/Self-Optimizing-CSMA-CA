# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-green.svg)](https://gymnasium.farama.org/)
[![Course](https://img.shields.io/badge/Course-Autonomous%20Networking-orange.svg)](https://www.uniroma1.it/)
[![Institution](https://img.shields.io/badge/Sapienza-University%20of%20Rome-red.svg)](https://www.uniroma1.it/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

Carrier Sense Multiple Access with Collision Avoidance (**CSMA/CA**) is the fundamental medium access control (MAC) protocol of the IEEE 802.11 (Wi-Fi) Distributed Coordination Function (DCF). Under dense or saturated traffic conditions, its standard **Binary Exponential Backoff (BEB)** mechanism suffers from heavy collision overhead, channel wastage, and short-term capture effects due to its uncoordinated, memoryless doubling of the Contention Window ($CW$).

This project provides an **autonomous Multi-Agent Reinforcement Learning (MARL)** and **Multi-Armed Bandit (MAB)** optimization suite operating over a unified IEEE 802.11 DCF MAC/PHY model:
1. **IEEE 802.11 DCF Standard BEB (Heuristic Baseline):** Deterministic, memoryless doubling of $CW \in \{16, 32, 64, 128, 256, 512, 1024\}$ ($m = 6$ stages) on collision and reset to $CW_{\min}=16$ on ACK.
2. **Decentralized Stateless Multi-Armed Bandits (MAC-Layer ACK/Timeout Feedback):** Four canonical exploration-exploitation strategies (*Pure Greedy*, *Constant $\epsilon$-Greedy*, *Optimistic Initial Values*, and *Discounted UCB1*) evaluated across $n = 20$ random seeds without channel history.
3. **Deep Q-Networks (IDQN with Parameter Sharing — V1 to V4):**
   * **V1 (Conservative RL):** Suffers from risk-aversion collapse ($CW=128$, leaving the channel idle $\approx 87\%$ of virtual slots with high median delay).
   * **V2 (Aggressive RL):** Severe tragedy of the commons ($46.48\%$ collisions, packet jamming).
   * **V3 (History-Augmented RL):** Expanded 6D state space with channel history, constrained by selfish incentives ($31.61\%$ collisions).
   * **V4 (Cooperative MARL & Real CSMA Physics):** **The Balanced Pareto Operating Point.** Combines realistic carrier sense countdown freezing with cooperative social-welfare reward shaping, achieving **$0\text{ bytes}$** of inter-node signaling overhead and **$19.02\text{ KB}$** memory footprint.
4. **Analytical Validation (Bianchi, 2000) & Hand-Worked 2-Node Trace:** Exact 2D Markov chain fixed-point solver ($m=6$), theoretical optimal channel capacity $S^* = 0.5391$, and step-by-step analytical MDP/Bellman verification (`tests/test_tiny_case_hand.py`).
5. **Scalability & Zero-Shot Generalization Stress-Testing:** Multi-density benchmark evaluating policies across $N \in [5, 10, 20, 30, 50]$ stations over $n = 20$ seeds under Zero-Shot transfer from $N=10$ and optional per-density retraining.
6. **30-Seed Lecture-Aligned Validation (`scripts/experiments.py`):** Benchmarks against a fairly tuned static baseline (`CW=64`) and Bianchi's oracle $S^*$, non-stationary traffic surges ($N: 5 \to 25 \to 10$), $\gamma$ and $\varepsilon$ ablations, and behavioral vs. numerical convergence diagnostics.

---

## 📊 Performance Benchmarks & Analysis

### 1. Steady-State Multi-Seed Benchmark ($N = 10$, $n = 20$ Seeds, $50{,}000$ Slots post-$1{,}000$-slot Warm-Up: Mean $\pm$ 95% CI)

| Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Packet Delay Mean ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.4931 \pm 0.0007$ | $22.34\% \pm 0.14\%$ | $404.0 \pm 1.0$ | $200.0$ / $1218.0$ | $0.9899 \pm 0.0031$ |
| **Bandit (Adaptive UCB1)** | **$0.5138 \pm 0.0008$** | $16.71\% \pm 0.16\%$ | **$388.9 \pm 0.6$** | $231.0$ / $1270.0$ | $0.9970 \pm 0.0007$ |
| **V1 (Conservative RL)** | $0.5091 \pm 0.0008$ | **$6.87\% \pm 0.15\%$** | $392.4 \pm 0.6$ | $373.0$ / **$806.0$** | $0.9995 \pm 0.0001$ |
| **V2 (Aggressive RL)** | $0.3623 \pm 0.0010$ | $46.48\% \pm 0.15\%$ | $551.6 \pm 1.5$ | $410.0$ / $1486.0$ | $0.9994 \pm 0.0001$ |
| **V3 (RL + History)** | $0.4473 \pm 0.0011$ | $31.61\% \pm 0.18\%$ | $446.8 \pm 1.1$ | $375.0$ / $1079.0$ | **$0.9997 \pm 0.0000$** |
| **V4 (Cooperative MARL & Real CSMA)** | **$0.5020 \pm 0.0008$** | **$20.17\% \pm 0.14\%$** | **$398.0 \pm 0.6$** | **$185.0$** / $1459.0$ | **$0.9983 \pm 0.0004$** |
| *Bianchi Analytical BEB (Theory, $m=6$)* | *0.5084* | *22.47%* | *---* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal $S^*$* | *0.5391* | *11.64% ($p^*=21.46\%$)* | *---* | *---* | *1.0000* |

> **95% CI Non-Overlap Test (BEB vs. DQN V4):** All four primary metrics—Normalized Throughput $S$ ($+1.8\%$), Collision Rate ($-9.7\%$ relative), Mean Packet Delay ($-1.5\%$, with $-7.5\%$ median delay reduction), and Jain's Fairness ($+0.0084$)—show **statistically disjoint 95% confidence intervals**.

<p align="center">
  <img src="results/head_to_head_beb_vs_v4.png" alt="Head-to-Head Protocol Benchmark: BEB vs V4" width="950"/>
</p>

<p align="center">
  <img src="results/delay_cdf_comparison.png" alt="Empirical Packet Access Delay CDF (20 Seeds)" width="850"/>
</p>

### 2. Multi-Objective Pareto Trade-Off ($N = 10$, Seed = 42, $50{,}000$ Slots)

<p align="center">
  <img src="results/pareto_front_v4.png" alt="Multi-Objective Pareto Frontier" width="850"/>
</p>

### 3. Stateless Multi-Armed Bandit Ablation ($N = 10$, Mean $\pm$ 95% CI over $n = 20$ Seeds)

| Protocol / Bandit Strategy | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.4931 \pm 0.0007$ | $22.34\% \pm 0.14\%$ | $204.1$ / **$1216.5$** | 0.9899 | Deterministic doubling ($16..1024$) |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4648 \pm 0.0134$ | $28.07\% \pm 2.73\%$ | $272.3$ / $1314.6$ | 0.7682 | $57.5\% / 25.5\% / 14.1\% / 2.8\%$ |
| **MAB: $\epsilon$-Greedy ($\epsilon=0.10$)** | $0.4981 \pm 0.0032$ | $21.09\% \pm 0.73\%$ | $246.2$ / $1321.9$ | 0.9730 | $41.9\% / 31.0\% / 17.9\% / 9.2\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4578 \pm 0.0119$ | $29.54\% \pm 2.30\%$ | $285.8$ / $1329.6$ | 0.8001 | $58.5\% / 30.4\% / 8.4\% / 2.7\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | **$0.5138 \pm 0.0008$** | **$16.71\% \pm 0.16\%$** | $231.4$ / $1269.3$ | **0.9970** | $31.2\% / 27.4\% / 23.9\% / 17.4\%$ |
| **DQN V4 (Context-Aware MARL)** | $0.5020 \pm 0.0008$ | $20.17\% \pm 0.14\%$ | **$184.4$** / $1458.3$ | **0.9983** | Context-conditioned on $H_5$ |

<p align="center">
  <img src="results/bandit_comparison.png" alt="Stateless Multi-Armed Bandit Comparison" width="950"/>
</p>

### 4. Scalability & Zero-Shot Generalization Stress-Test ($N = 5$ to $50$ Stations, $n = 20$ Seeds)

| Contending Stations ($N$) | Empirical BEB $m=6$ $S$ ($\text{CI}_{95}$) | Discounted UCB1 $S$ ($\text{CI}_{95}$) | **DQN V4 Zero-Shot $S$ ($\text{CI}_{95}$)** | V4 Collision Rate ($\text{CI}_{95}$) | V4 vs. BEB Fairness |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | $0.5226 \pm 0.0007$ | $0.5189 \pm 0.0009$ | **$0.5296 \pm 0.0009$** | **$12.62\% \pm 0.18\%$** | **0.9993** vs. 0.9974 |
| **10** | $0.4931 \pm 0.0007$ | **$0.5138 \pm 0.0008$** | **$0.5020 \pm 0.0008$** | **$20.17\% \pm 0.14\%$** | **0.9983** vs. 0.9899 |
| **20** | **$0.4603 \pm 0.0007$** | $0.4340 \pm 0.0011$ | $0.4562 \pm 0.0012$ | $29.74\% \pm 0.20\%$ | **0.9978** vs. 0.9776 |
| **30** | **$0.4392 \pm 0.0006$** | $0.3534 \pm 0.0015$ | $0.4197 \pm 0.0011$ | $36.49\% \pm 0.17\%$ | **0.9975** vs. 0.9697 |
| **50** | **$0.4095 \pm 0.0008$** | $0.2365 \pm 0.0013$ | $0.3565 \pm 0.0012$ | $47.33\% \pm 0.18\%$ | **0.9958** vs. 0.9512 |

> **Regime Analysis:** V4 Zero-Shot outperforms empirical BEB at light-to-moderate contention ($N \in \{5, 10\}$) and dominates stateless D-UCB1 across all dense regimes ($+50.7\%$ throughput at $N=50$). For $N \ge 20$, standard BEB ($m=6$, up to $CW=1024$) achieves higher aggregate throughput because V4's discrete action head is capped at $CW_{\max}=128$ ($m=3$), though V4 prevents short-term channel capture and preserves near-perfect fairness ($0.9958$ vs. $0.9512$).

<p align="center">
  <img src="results/scalability_analysis.png" alt="Scalability Stress-Test" width="950"/>
</p>

### 5. Stationary Tuned Baseline (`CW=64`) vs. Non-Stationary Regime Shift ($N: 5 \to 25 \to 10$, $n = 30$ Seeds)

| Protocol / Policy | Stationary $N=10$ $S$ ($\text{CI}_{95}$) | Stationary $N=10$ Collision % | Non-Stationary ($5 \to 25 \to 10$) $S$ ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: |
| **Oracle: Bianchi Analytical Limit ($S^*$)** | `0.5391 ± 0.0000` | `11.64% ± 0.00%` | — |
| **Fairly Tuned Static Rule (`CW=64`)** | **`0.5213 ± 0.0009`** | **`13.50% ± 0.15%`** | `0.4798 ± 0.0006` |
| **Standard IEEE 802.11 BEB ($m=6$)** | `0.4929 ± 0.0007` | `22.39% ± 0.12%` | **`0.4842 ± 0.0005`** |
| **Stateless Bandit (Discounted UCB1)** | `0.5133 ± 0.0008` | `16.83% ± 0.17%` | `0.4596 ± 0.0009` |
| **DQN V4 (Context-Aware Cooperative MARL)** | `0.5027 ± 0.0010` | `20.04% ± 0.18%` | **`0.4836 ± 0.0010`** |

> **When RL Is Warranted:** At fixed, known $N=10$, a fairly tuned static rule (`CW=64`, nearest power-of-two to theoretical $CW^* \approx 74.5$) approaches Bianchi's ceiling ($S = 0.5213$). Under abrupt traffic surges ($N: 5 \to 25 \to 10$), both `CW=64` ($0.4798$) and stateless D-UCB1 ($0.4596$) degrade, whereas **DQN V4** ($0.4836 \pm 0.0010$) adapts via channel history $H_5$ without knowing $N$.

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
│   ├── plot_head_to_head.py         # 20-seed 95% CI benchmark, BEB vs. V4 plot & Delay CDF
│   ├── scalability.py               # 20-seed scalability and zero-shot stress-test (N=5..50)
│   ├── compare_bandits.py           # 20-seed MAB ablation & CW action distribution script
│   ├── rl_metrics.py                # RL-specific protocol evaluation (t*, overhead, sensitivity)
│   └── experiments.py               # 30-seed lecture benchmarks (gamma/eps, non-stationary, CW=64 & S*)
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
│   ├── head_to_head_beb_vs_v4.png   # 3-panel 20-seed 95% CI comparison: BEB vs. V4
│   ├── delay_cdf_comparison.png     # Empirical packet access delay CDF across 20 seeds
│   ├── scalability_analysis.png     # 3-panel 20-seed scalability curve across N stations
│   ├── bandit_comparison.png        # 2-panel 20-seed MAB action distribution & density scaling
│   ├── rl_training_vs_eval.png      # Convergence t* & exploration cost vs. frozen evaluation
│   ├── non_stationary_adaptation.png # 30-seed non-stationary density shift (N: 5 -> 25 -> 10)
│   ├── epsilon_and_convergence_analysis.png # 30-seed exploration cost & behavioral vs. TD convergence
│   └── *.json                       # Exported 20-seed & 30-seed benchmark metrics
│
├── docs/                            # Detailed academic documentation
│   ├── REPORT.md                    # Master academic report (methodology, 20/30-seed CI, critique)
│   ├── PROJECT_GUIDE.md             # Comprehensive Italian study & oral defense guide
│   └── IMPROVEMENTS.md              # SOTA extensions (MAPPO, Contextual Bandits, Wi-Fi 6/7)
│
└── tests/                           # Automated unit testing suite (20 unit tests)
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
Available interactive options:
* `[0]` Run Baseline (Standard IEEE 802.11 BEB Heuristic)
* `[B]` Run Bandit Baseline (Stateless Adaptive UCB1)
* `[1]`–`[4]` Train & Evaluate Method 1 to Method 4 (V4 Recommended)
* `[M]` Multi-Armed Bandit Comparison (20-Seed 95% CI: Greedy vs. $\epsilon$-Greedy vs. Optimistic Init vs. UCB1)
* `[A]` Run All in Sequence (Full 13-Step Pipeline: Training + 20-Seed CI + Scalability + RL Metrics + 30-Seed Experiments + Tests)
* `[E]` Multi-Model Evaluation Table (with Bianchi bounds)
* `[H]` Head-to-Head Multi-Seed Benchmark (20-Seed 95% CI: `BEB` vs. `V4` + Delay CDF)
* `[S]` Run Scalability & Generalization Stress-Test (20-Seed 95% CI across $N=5..50$)
* `[P]` Generate Pareto Frontier Analysis Plot
* `[T]` Run Automated Unit Tests (20 unit tests including hand-worked 2-node MDP trace)
* `[R]` Evaluate RL-Specific Protocol Metrics (Convergence $t^*$, Exploration Cost, Overhead, Sensitivity)
* `[X]` Run 30-Seed Lecture-Aligned Experiments ($\gamma$/$\varepsilon$ Ablations, Non-Stationary $5 \to 25 \to 10$, `CW=64` & Bianchi $S^*$)

#### Option B: Direct CLI Commands
```bash
# Run everything sequentially in order (13 steps)
python main.py --all

# Run Method 4 (Cooperative MARL & Real CSMA Physics)
python main.py --run 4

# Run 20-seed 95% CI statistical benchmark across all models, BEB vs. V4 plot & Delay CDF
python main.py --head-to-head

# Run 20-seed 95% CI comparison of all 4 Multi-Armed Bandit strategies
python main.py --bandits

# Run 20-seed Scalability Benchmark (Zero-Shot across N=[5, 10, 20, 30, 50])
python main.py --scalability

# Run Scalability Benchmark with dedicated retraining per density N
python main.py --scalability --retrain

# Run RL-specific protocol evaluation (convergence time, exploration cost, overhead, sensitivity)
python main.py --rl-metrics

# Run 30-seed lecture benchmarks (gamma/epsilon ablations, non-stationary shift, CW=64 & S*)
python main.py --experiments

# Print comparative benchmark table with Bianchi analytical bounds
python main.py --evaluate

# Generate high-resolution Pareto frontier plots
python main.py --plot

# Run the automated unit test suite (20 unit tests)
python main.py --test
```

---

## 🔬 Scientific Methodology & IEEE 802.11 PHY Model

### Physical Airtime Accounting
Channel time is accounted following standard IEEE 802.11 DCF parameters (with a $1{,}000$-slot transient warm-up discarded prior to steady-state measurement):
* Idle backoff slot duration: $\sigma = 1.0$ (e.g. $9\,\mu\text{s}$)
* Useful data payload duration: $T_{\text{payload}} = 20.0$ slots
* Successful transmission slot duration: $T_s = 30.0$ slots ($\text{DIFS} + \text{Data} + \text{SIFS} + \text{ACK}$)
* Collision slot duration: $T_c = 26.0$ slots ($\text{DIFS} + \text{Data} + \text{ACK Timeout}$)

The **Normalized Physical Throughput $S$** is computed as:
$$S = \frac{\sum T_{\text{payload}}}{T_{\text{total}}}$$

### Bianchi (2000) Analytical Validation
The framework includes an analytical solver for Bianchi's non-linear 2D Markov chain model:
$$\tau(p) = \frac{2(1-2p)}{(1-2p)(W+1) + pW(1-(2p)^m)}, \quad p = 1 - (1 - \tau)^{N-1}$$
The fixed point is solved via bisection, validating empirical baseline results against theoretical predictions ($S = 0.5084$ and $22.47\%$ collision probability for $N=10$, $W=16$, $m=6$, matching empirical collision rate $22.34\% \pm 0.14\%$ within $0.13\%$).

---

## 📜 License & Citation

Distributed under the MIT License. Developed for the **Autonomous Networking** MSc course at Sapienza University of Rome.
