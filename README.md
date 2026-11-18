# CSMA/CA Multi-Agent Reinforcement Learning: Dynamic Contention Window Optimization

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

This project provides an **autonomous Multi-Agent Reinforcement Learning (MARL)** and **Bandit** optimization suite comparing:
1. **IEEE 802.11 DCF Standard BEB (Heuristic Baseline):** Stateless doubling of $CW$ on collision.
2. **Decentralized Multi-Armed Bandit (Adaptive D-UCB1):** Adaptive arm selection without temporal history.
3. **Deep Q-Networks (IDQN with Parameter Sharing - V1 to V4):**
   * **V1 (Conservative RL):** Suffers from the risk-aversion collapse.
   * **V2 (Aggressive RL):** Severe tragedy of the commons ($27.3\%$ collisions).
   * **V3 (History-Augmented RL):** Expanded state space, constrained by selfish incentives.
   * **V4 (Cooperative MARL & Real CSMA Physics):** **The Breakthrough.** Combines realistic carrier sense countdown freezing with cooperative social-welfare reward shaping.
4. **Analytical Validation (Bianchi, 2000):** Exact 2D Markov chain model predictions and theoretical optimal channel capacity $S^*$.
5. **Scalability & Generalization Stress-Testing:** Multi-density benchmark evaluating policies across varying station counts $N \in [5, 10, 20, 30, 50]$ under Zero-Shot transfer from $N=10$ and per-density Retraining.

---

## 📊 Performance Benchmark & Pareto Frontier

### Multi-Objective Benchmark Summary (10 Contending Stations, Unified 802.11 PHY)

| Protocol / Model Variant | Throughput (Packets) | Total Collisions | Collision Rate (%) | Norm. Throughput $S$ | Avg Delay (slots) | Jain's Fairness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | 17,254 | 5,984 | 25.75% | 0.3802 | 52.60 | 0.9920 |
| **Bandit (Adaptive UCB1)** | 16,840 | 3,120 | 15.63% | 0.4150 | 48.19 | 0.9935 |
| **V1 (RL Conservative)** | 6,895 | 511 | 6.90% | 0.1740 | 114.94 | 0.9850 |
| **V2 (RL Aggressive)** | 17,608 | 6,628 | 27.33% | 0.3710 | 53.91 | 0.9910 |
| **V3 (RL + History)** | 6,786 | 496 | 6.81% | 0.1715 | 116.62 | 0.9870 |
| **V4 (Cooperative MARL)** | **19,100** | **1,774** | **8.50%** | **0.4680** | **42.74** | **0.9950** |
| *Bianchi Analytical BEB (Theory)* | *---* | *---* | *25.75%* | *0.3802* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal $S^*$* | *---* | *---* | *10.82%* | *0.8407* | *---* | *1.0000* |

```
    Normalized Throughput S
         ^
   0.84 -| - - - - - - - - - - - - - - - - - - - - - - - - - - - Bianchi Optimal S*
         |
   0.48 -|                              ★ V4 Cooperative Breakthrough (S=0.468, 8.5% coll.)
   0.42 -|                              P Bandit UCB1 (S=0.415, 15.6% coll.)
   0.38 -|                              ■ Baseline BEB (S=0.380, 25.8% coll.)
   0.37 -|                                           ▲ V2 Aggressive (S=0.371, 27.3% coll.)
         |
   0.17 -|   ● V1 Conservative (S=0.174, 6.9% coll.)
         |   ◆ V3 History (S=0.172, 6.8% coll.)
         +------------------------------------------------------------>
         0%        5%        10%       15%       20%       25%       30%
                                Collision Rate (%) [Lower is Better]
```

---

## 🗂️ Project Structure

```text
CSMA-CA-Project/
├── README.md                      # Primary documentation & quickstart
├── pyproject.toml                 # Modern package configuration & metadata
├── requirements.txt               # Pinned dependencies
├── .gitignore                     # Git exclusion rules
├── main.py                        # Master unified interactive & CLI runner
│
├── src/
│   └── csma_rl/                   # Core modular package
│       ├── __init__.py            # Package exports
│       ├── envs/                  # Gymnasium network environments
│       │   ├── __init__.py
│       │   └── csma_env.py        # Unified IEEE 802.11 DCF CSMAEnv (V1-V4 + make_env)
│       ├── agents/                # Protocol and learning agents
│       │   ├── __init__.py
│       │   ├── baseline.py        # Standard IEEE 802.11 BEB heuristic agent
│       │   ├── mab_agent.py       # Decentralized Discounted UCB1 Multi-Armed Bandit
│       │   └── dqn_agent.py       # Deep Q-Network with parameter sharing & multi-device
│       └── utils/                 # Utilities and helper modules
│           ├── __init__.py
│           ├── metrics.py         # Bianchi (2000) solver, Jain's fairness, airtime metrics
│           ├── plotting.py        # High-DPI Pareto and learning curve visualizers
│           └── config.py          # Centralized physical layer timing & hyperparameters
│
├── scripts/                       # Command-line execution scripts
│   ├── run_baseline.py            # Standalone standard BEB simulation runner
│   ├── train.py                   # Unified CLI training script (v1, v2, v3, v4)
│   ├── evaluate.py                # Comparative benchmark evaluator with Bianchi bounds
│   ├── plot_pareto.py             # Script to generate Pareto frontier analysis plots
│   └── scalability.py            # Scalability and generalization stress-test across N stations
│
├── models/                        # Pre-trained neural network checkpoints
│   ├── dqn_csma.pth               # V1 checkpoint
│   ├── dqn_csma_v2.pth            # V2 checkpoint
│   ├── dqn_csma_v3.pth            # V3 checkpoint
│   ├── dqn_csma_v4.pth            # V4 checkpoint
│   └── dqn_csma_v4_n*.pth         # Optional per-N retrained checkpoints
│
├── results/                       # Generated publication plots and figures
│   ├── learning_curves.png        # Training dynamics
│   ├── pareto_front_analysis.png  # Multi-objective Pareto front
│   ├── pareto_front_v4.png        # Final V4 breakthrough plot
│   ├── scalability_analysis.png   # 3-panel scalability curve across N stations
│   └── scalability_results.json   # Exported scalability benchmark metrics
│
├── docs/                          # Detailed academic documentation
│   ├── REPORT.md                  # Master report with Bianchi theory, math, & findings
│   └── IMPROVEMENTS.md            # SOTA extensions (MAPPO, Contextual Bandits, Wi-Fi 6/7)
│
└── tests/                         # Automated unit testing suite
    ├── __init__.py
    ├── test_metrics.py            # Validation of Jain's fairness and Bianchi analytical solvers
    ├── test_envs.py               # Gymnasium reset/step and carrier sense freezing tests
    └── test_agents.py             # Baseline BEB mapping, UCB1 bandit, and DQN forward tests
```

---

## ⚡ Quickstart & Installation

### 1. Prerequisites & Environment Setup
Install dependencies in your active Python or Conda environment:

```bash
pip install -r requirements.txt
```

### 2. Execution Modes (Interactive & CLI)

The project includes an all-in-one controller in `main.py`:

#### Option A: Interactive Menu (Recommended)
Simply launch `main.py` without arguments:
```bash
python main.py
```
This displays an interactive terminal menu allowing you to choose any method:
* `[0]` Run Baseline (Standard BEB)
* `[B]` Run Bandit Baseline (Adaptive UCB1)
* `[1]` Train & Evaluate Method 1 (Conservative RL)
* `[2]` Train & Evaluate Method 2 (Aggressive RL)
* `[3]` Train & Evaluate Method 3 (History-based RL)
* `[4]` Train & Evaluate Method 4 (Cooperative MARL & Real CSMA Physics — Recommended)
* `[A]` Run All in Sequence (Full Pipeline)
* `[E]` Multi-Model Evaluation Table (with Bianchi bounds)
* `[P]` Generate Pareto Frontier Analysis Plot
* `[S]` Run Scalability & Generalization Stress-Test (N=5..50)
* `[T]` Run Automated Unit Tests

#### Option B: Direct CLI Commands
```bash
# Run everything sequentially in order (Baseline -> Bandit -> V1 -> V2 -> V3 -> V4 -> Plot)
python main.py --all

# Run Method 4 (Cooperative MARL & Real CSMA Physics)
python main.py --run 4

# Run Decentralized Adaptive UCB1 Bandit
python main.py --run b

# Run standard IEEE 802.11 BEB baseline
python main.py --run 0

# Print comparative benchmark table with Bianchi analytical bounds
python main.py --evaluate

# Generate high-resolution Pareto frontier plots
python main.py --plot

# Run Scalability Benchmark (Zero-Shot across N=[5, 10, 20, 30, 50])
python main.py --scalability

# Run Scalability Benchmark with dedicated retraining per density N
python main.py --scalability --retrain

# Or run the scalability benchmark directly via its dedicated script:
python scripts/scalability.py --nodes 5 10 20 30 50 --retrain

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
The fixed point is solved via bisection, validating empirical baseline results against theoretical predictions ($S \approx 0.3802$ for $N=10$, $W=16$, $m=3$).

### Scalability & Zero-Shot Generalization
To test whether autonomous MAC policies scale to dense deployments without retraining, the framework evaluates performance across $N \in [5, 10, 20, 30, 50]$ stations:
1. **Zero-Shot Transfer:** The policy trained strictly on $N=10$ stations is deployed directly onto higher/lower densities. Since state observations rely on local channel history ($H_5$) and collisions rather than node IDs, V4 exhibits robust out-of-distribution generalization.
2. **Per-Density Retraining:** Stations are retrained specifically for each station density $N$ to discover the theoretical adaptation ceiling under severe contention.
3. **Publication-Grade 3-Panel Visualizations:** Automatically generates `results/scalability_analysis.png` comparing Throughput $S(N)$, Collision Rate (%), and Access Delay against both empirical BEB and analytical Bianchi bounds.

---

## 🧪 Running Unit Tests

Run the built-in test suite to verify environment dynamics, agent policies, and Bianchi metrics:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📚 Key Documents

* 📄 **[Full Academic Report (docs/REPORT.md)](docs/REPORT.md):** Complete technical report with Bianchi Markov chain modeling, mathematical proofs, experimental results, and Pareto trade-off analysis.
* 🚀 **[Future Work Roadmap (docs/IMPROVEMENTS.md)](docs/IMPROVEMENTS.md):** Detailed technical roadmap covering MAPPO, Contextual Bandits (LinUCB), IEEE 802.11ax/be Wi-Fi 6/7 OFDMA scheduling, non-saturated Poisson traffic, and ns-3 co-simulation.

---

## 📜 License & Citation

Distributed under the MIT License. Developed for the **Autonomous Networking** MSc course at Sapienza University of Rome.
