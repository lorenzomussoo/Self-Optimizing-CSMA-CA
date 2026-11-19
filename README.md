# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-green.svg)](https://gymnasium.farama.org/)
[![Course](https://img.shields.io/badge/Course-Autonomous%20Networking-orange.svg)](https://www.uniroma1.it/)
[![Institution](https://img.shields.io/badge/Sapienza-University%20of%20Rome-red.svg)](https://www.uniroma1.it/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Autonomous Networking Master's Project**  
> Master of Science in Computer Science (Laurea Magistrale in Informatica)  
> **Sapienza University of Rome**

---

## 📌 Overview

Carrier Sense Multiple Access with Collision Avoidance (**CSMA/CA**) is the fundamental medium access control (MAC) protocol of the IEEE 802.11 (Wi-Fi) Distributed Coordination Function (DCF). Under dense or saturated traffic conditions, its standard **Binary Exponential Backoff (BEB)** mechanism suffers from heavy collision overhead, high channel wastage, and fairness degradation due to its uncoordinated, memoryless doubling of the Contention Window ($CW$).

This project provides an **autonomous Multi-Agent Reinforcement Learning (MARL)** and **Multi-Armed Bandit (MAB)** optimization suite operating over a unified IEEE 802.11 DCF MAC/PHY model:
1. **IEEE 802.11 DCF Standard BEB (Heuristic Baseline):** Deterministic, memoryless doubling of $CW \in \{16, 32, 64, 128\}$ on collision and reset to $CW_{\min}=16$ on ACK.
2. **Decentralized Stateless Multi-Armed Bandits (MAC-Layer ACK/Timeout Feedback):** Four canonical exploration-exploitation strategies (*Pure Greedy*, *Constant $\epsilon$-Greedy*, *Optimistic Initial Values*, and *Discounted UCB1*) evaluated across multiple random seeds without channel history.
3. **Deep Q-Networks (IDQN with Parameter Sharing — V1 to V4):**
   * **V1 (Conservative RL):** Suffers from risk-aversion collapse ($CW=128$, underutilizing channel bandwidth).
   * **V2 (Aggressive RL):** Severe tragedy of the commons ($46.64\%$ collisions, packet jamming).
   * **V3 (History-Augmented RL):** Expanded 6D state space with channel history, constrained by selfish incentives.
   * **V4 (Cooperative MARL & Real CSMA Physics):** **The Breakthrough.** Combines realistic carrier sense countdown freezing with cooperative social-welfare reward shaping.
4. **Analytical Validation (Bianchi, 2000):** Exact 2D Markov chain fixed-point solver and theoretical optimal channel capacity $S^*$.
5. **Scalability & Zero-Shot Generalization Stress-Testing:** Multi-density benchmark evaluating policies across $N \in [5, 10, 20, 30, 50]$ stations under Zero-Shot transfer from $N=10$ and optional per-density retraining.

---

## 📊 Performance Benchmarks & Analysis

### 1. Multi-Seed Statistical Benchmark ($N = 10$, 5 Seeds: Mean $\pm$ Std)

| Protocol / Model Variant | Packets (TX) | Collision Rate (%) | Norm. Throughput $S$ | Avg Delay (slots) | Jain's Fairness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $11,733 \pm 137$ | $24.99\% \pm 0.30\%$ | $0.4809 \pm 0.0021$ | $41.59 \pm 0.18$ | $0.9983 \pm 0.0005$ |
| **Bandit (Adaptive UCB1)** | $10,200 \pm 100$ | $16.81\% \pm 0.35\%$ | **$0.5134 \pm 0.0020$** | **$38.96 \pm 0.15$** | $0.9970 \pm 0.0006$ |
| **V1 (Conservative RL)** | $5,918 \pm 52$ | **$6.70\% \pm 0.19\%$** | $0.5096 \pm 0.0014$ | $39.25 \pm 0.11$ | $0.9993 \pm 0.0005$ |
| **V2 (Aggressive RL)** | $11,115 \pm 53$ | $46.64\% \pm 0.21\%$ | $0.3613 \pm 0.0013$ | $55.35 \pm 0.20$ | $0.9992 \pm 0.0002$ |
| **V3 (RL + History)** | **$12,012 \pm 69$** | $31.77\% \pm 0.48\%$ | $0.4464 \pm 0.0028$ | $44.81 \pm 0.28$ | **$0.9997 \pm 0.0001$** |
| **V4 (Cooperative MARL & Real CSMA)** | $11,055 \pm 33$ | **$19.95\% \pm 0.40\%$** | **$0.5031 \pm 0.0022$** | **$39.76 \pm 0.17$** | **$0.9982 \pm 0.0008$** |
| *Bianchi Analytical BEB (Theory)* | *---* | *24.96%* | *0.4969* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal $S^*$* | *---* | *11.64%* | *0.5391* | *---* | *1.0000* |

<p align="center">
  <img src="results/head_to_head_beb_vs_v4.png" alt="Head-to-Head Protocol Benchmark: BEB vs V4" width="950"/>
</p>

### 2. Multi-Objective Pareto Trade-Off ($N = 10$, Seed = 42, 50,000 Slots)

<p align="center">
  <img src="results/pareto_front_v4.png" alt="Multi-Objective Pareto Frontier" width="850"/>
</p>

### 3. Stateless Multi-Armed Bandit Ablation ($N = 10$, Mean $\pm$ Std over 5 Seeds)

| Protocol / Bandit Strategy | Norm. Throughput $S$ | Collision Rate (%) | Avg Delay (slots) | Jain's Fairness | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $0.4809 \pm 0.0021$ | $24.99\% \pm 0.30\%$ | $41.59 \pm 0.18$ | 0.9983 | Deterministic doubling |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4779 \pm 0.0217$ | $25.36\% \pm 5.01\%$ | $41.93 \pm 1.82$ | 0.7752 | $45.4\% / 33.3\% / 18.1\% / 3.2\%$ |
| **MAB: $\epsilon$-Greedy ($\epsilon=0.10$)** | $0.4950 \pm 0.0058$ | $21.76\% \pm 1.37\%$ | $40.41 \pm 0.48$ | 0.9736 | $44.9\% / 29.5\% / 16.7\% / 8.9\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4637 \pm 0.0205$ | $28.42\% \pm 4.00\%$ | $43.22 \pm 1.94$ | 0.8363 | $48.5\% / 39.6\% / 10.7\% / 1.3\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | **$0.5134 \pm 0.0020$** | **$16.81\% \pm 0.35\%$** | **$38.96 \pm 0.15$** | **0.9970** | $32.2\% / 27.6\% / 23.0\% / 17.2\%$ |
| **DQN V4 (Context-Aware MARL)** | $0.5031 \pm 0.0022$ | $19.95\% \pm 0.40\%$ | $39.76 \pm 0.17$ | **0.9982** | Context-conditioned on $H_5$ |

<p align="center">
  <img src="results/bandit_comparison.png" alt="Stateless Multi-Armed Bandit Comparison" width="950"/>
</p>

### 4. Scalability & Zero-Shot Generalization Stress-Test (5 to 50 Contending Stations)

<p align="center">
  <img src="results/scalability_analysis.png" alt="Scalability Stress-Test" width="950"/>
</p>

---

## 🗂️ Project Structure

```text
CSMA-CA-Project/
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
│       │   └── csma_env.py          # Unified IEEE 802.11 DCF CSMAEnv (V1-V4 + MAC ACK info)
│       ├── agents/                  # Protocol and learning agents
│       │   ├── __init__.py
│       │   ├── baseline.py          # Standard IEEE 802.11 BEB heuristic agent
│       │   ├── mab_agent.py         # Stateless MABs: Greedy, Eps-Greedy, Optimistic, D-UCB1
│       │   └── dqn_agent.py         # Deep Q-Network with parameter sharing & multi-device
│       └── utils/                   # Utilities and helper modules
│           ├── __init__.py
│           ├── metrics.py           # Bianchi (2000) solver, Jain's fairness, airtime metrics
│           ├── plotting.py          # High-DPI Pareto and learning curve visualizers
│           └── config.py            # Centralized physical layer timing & hyperparameters
│
├── scripts/                         # Command-line execution scripts
│   ├── run_baseline.py              # Standalone standard BEB simulation runner
│   ├── train.py                     # Unified CLI training script (v1, v2, v3, v4)
│   ├── evaluate.py                  # Comparative benchmark evaluator with Bianchi bounds
│   ├── plot_pareto.py               # Script to generate Pareto frontier analysis plots
│   ├── plot_head_to_head.py         # 5-seed statistical benchmark & BEB vs. V4 plot
│   ├── scalability.py               # Scalability and generalization stress-test across N stations
│   └── compare_bandits.py           # Multi-seed MAB ablation & CW action distribution script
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
│   ├── head_to_head_beb_vs_v4.png   # 3-panel 5-seed statistical comparison: BEB vs. V4
│   ├── scalability_analysis.png     # 3-panel scalability curve across N stations
│   ├── bandit_comparison.png        # 2-panel MAB action distribution & density scaling
│   └── *.json                       # Exported benchmark metrics
│
├── docs/                            # Detailed academic documentation
│   ├── REPORT.md                    # Master report with Bianchi theory, math, & findings
│   ├── PROJECT_GUIDE.md             # Comprehensive Italian study & oral defense guide
│   └── IMPROVEMENTS.md              # SOTA extensions (MAPPO, Contextual Bandits, Wi-Fi 6/7)
│
└── tests/                           # Automated unit testing suite (16 unit tests)
    ├── __init__.py
    ├── test_metrics.py              # Validation of Jain's fairness and Bianchi analytical solvers
    ├── test_envs.py                 # Gymnasium reset/step and carrier sense freezing tests
    └── test_agents.py               # Baseline BEB mapping, 4 MAB strategies, and DQN tests
```

---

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
* `[M]` Multi-Armed Bandit Comparison (Greedy vs. $\epsilon$-Greedy vs. Optimistic Init vs. UCB1)
* `[A]` Run All in Sequence (Baseline $\rightarrow$ Bandit $\rightarrow$ V1..V4 $\rightarrow$ Evaluation $\rightarrow$ Pareto $\rightarrow$ MABs $\rightarrow$ Head-to-Head)
* `[E]` Multi-Model Evaluation Table (with Bianchi bounds)
* `[H]` Head-to-Head Multi-Seed Benchmark (`BEB` vs. `V4` + All Models Mean $\pm$ Std)
* `[S]` Run Scalability & Generalization Stress-Test ($N=5..50$)
* `[P]` Generate Pareto Frontier Analysis Plot
* `[T]` Run Automated Unit Tests

#### Option B: Direct CLI Commands
```bash
# Run everything sequentially in order
python main.py --all

# Run Method 4 (Cooperative MARL & Real CSMA Physics)
python main.py --run 4

# Run 5-seed statistical benchmark across all models & BEB vs. V4 plot
python main.py --head-to-head

# Run multi-seed comparison of all 4 Multi-Armed Bandit strategies
python main.py --bandits

# Run Scalability Benchmark (Zero-Shot across N=[5, 10, 20, 30, 50])
python main.py --scalability

# Run Scalability Benchmark with dedicated retraining per density N
python main.py --scalability --retrain

# Print comparative benchmark table with Bianchi analytical bounds
python main.py --evaluate

# Generate high-resolution Pareto frontier plots
python main.py --plot

# Run the automated unit test suite
python main.py --test
```

---

## 🔬 Scientific Methodology & IEEE 802.11 PHY Model

### Physical Airtime Accounting
Channel time is accounted following standard IEEE 802.11 DCF parameters:
* Idle backoff slot duration: $\sigma = 1.0$ (e.g. $9\,\mu\text{s}$)
* Useful data payload duration: $T_{\text{payload}} = 20.0$ slots
* Successful transmission slot duration: $T_s = 30.0$ slots ($\text{DIFS} + \text{Data} + \text{SIFS} + \text{ACK}$)
* Collision slot duration: $T_c = 26.0$ slots ($\text{DIFS} + \text{Data} + \text{ACK Timeout}$)

The **Normalized Physical Throughput $S$** is computed as:
$$S = \frac{\sum T_{\text{payload}}}{T_{\text{total}}}$$

### Bianchi (2000) Analytical Validation
The framework includes an analytical solver for Bianchi's non-linear 2D Markov chain model:
$$\tau(p) = \frac{2(1-2p)}{(1-2p)(W+1) + pW(1-(2p)^m)}, \quad p = 1 - (1 - \tau)^{N-1}$$
The fixed point is solved via bisection, validating empirical baseline results against theoretical predictions ($S = 0.4969$ and $24.96\%$ collision probability for $N=10$, $W=16$, $m=3$).

---

## 📜 License & Citation

Distributed under the MIT License. Developed for the **Autonomous Networking** MSc course at Sapienza University of Rome.
