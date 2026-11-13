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

Carrier Sense Multiple Access with Collision Avoidance (**CSMA/CA**) is the foundation of the IEEE 802.11 (Wi-Fi) Distributed Coordination Function (DCF). Under dense or saturated traffic conditions, its standard **Binary Exponential Backoff (BEB)** mechanism suffers from catastrophic collision overhead, high channel wastage, and fairness degradation due to its uncoordinated, memoryless doubling of the Contention Window ($CW$).

This repository presents an **autonomous Multi-Agent Reinforcement Learning (MARL)** solution using **Deep Q-Networks (DQN) with parameter sharing**. By reformulating decentralized medium access as a cooperative game and embedding **realistic physical carrier sensing rules**, our **V4 architecture** breaks the selfish Pareto barrier:

* **+10.7% Higher Throughput:** 19,100 delivered packets vs. 17,254 for standard BEB (over 50,000 steps).
* **-67.0% Fewer Collisions:** Slashes collision rate from 25.75% down to **8.50%**.
* **Near-Perfect Equity:** **Jain's Fairness Index = 0.9950**.

---

## 📊 Performance Benchmark & Pareto Frontier

### Multi-Objective Benchmark Summary (10 Nodes, 50,000 Steps)

| Protocol / Model Variant | Throughput (Packets) | Total Collisions | Collision Rate (%) | Jain's Fairness | Channel Efficiency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | 17,254 | 5,984 | 25.75% | 0.9920 | 0.3451 |
| **V1 (RL Conservative)** | 6,895 | 511 | 6.90% | 0.9850 | 0.1379 |
| **V2 (RL Aggressive)** | 17,608 | 6,628 | 27.33% | 0.9910 | 0.3522 |
| **V3 (RL + History)** | 6,786 | 496 | 6.81% | 0.9870 | 0.1357 |
| **V4 (RL Cooperative & Real CSMA)** | **19,100** | **1,774** | **8.50%** | **0.9950** | **0.3820** |

```
    Throughput (Packets)
         ^
  20000 -|                                          ★ V4 Cooperative Breakthrough
         |                                            (19100 TX, 8.5% Collisions)
  18000 -|                          ■ Baseline (17254, 25.75%)
         |                                           ▲ V2 Aggressive (17608, 27.33%)
  16000 -|
         |
  12000 -|
         |
   8000 -|   ● V1 Conservative (6895, 6.9%)
         |   ◆ V3 History (6786, 6.81%)
   4000 -|
         +------------------------------------------------------------>
         0%        5%        10%       15%       20%       25%       30%
                                Collision Rate (%) [Lower is Better]
```

---

## 🗂️ Project Structure

The codebase is organized following modern Python engineering and research standards:

```text
CSMA-CA-Project/
├── README.md                      # Primary project documentation & quickstart
├── REPORT.md                      # Comprehensive academic & technical report
├── IMPROVEMENTS.md                # Roadmap of suggested future improvements
├── pyproject.toml                 # Package configuration & metadata
├── requirements.txt               # Pinned dependencies
├── .gitignore                     # Git exclusion rules
├── main.py                        # Master unified CLI entrypoint
│
├── src/
│   └── csma_rl/                   # Core modular package
│       ├── __init__.py            # Package exports
│       ├── envs/                  # Gymnasium network environments
│       │   ├── __init__.py
│       │   ├── base_env.py        # Dynamic environment factory (make_env)
│       │   ├── csma_v1.py         # V1: Conservative RL environment
│       │   ├── csma_v2.py         # V2: Aggressive reward shaping environment
│       │   ├── csma_v3.py         # V3: Expanded state space with channel history
│       │   └── csma_v4.py         # V4: Cooperative MARL + Real Carrier Sense Physics
│       ├── agents/                # Protocol and learning agents
│       │   ├── __init__.py
│       │   ├── baseline.py        # Standard IEEE 802.11 BEB heuristic agent
│       │   └── dqn_agent.py       # Deep Q-Network with parameter sharing & multi-device
│       └── utils/                 # Utilities and helper modules
│           ├── __init__.py
│           ├── metrics.py         # Jain's fairness, collision rate, channel efficiency
│           ├── plotting.py        # High-DPI Pareto and learning curve visualizers
│           └── config.py          # Centralized simulation and training hyperparameters
│
├── scripts/                       # Command-line execution scripts
│   ├── run_baseline.py            # Standalone standard BEB simulation runner
│   ├── train.py                   # Unified CLI training script (v1, v2, v3, v4)
│   ├── evaluate.py                # Comparative benchmark evaluator across models
│   └── plot_pareto.py             # Script to generate Pareto frontier analysis plots
│
├── models/                        # Pre-trained neural network checkpoints
│   ├── dqn_csma.pth               # V1 checkpoint
│   ├── dqn_csma_v2.pth            # V2 checkpoint
│   └── dqn_csma_v3.pth            # V3 checkpoint
│
├── results/                       # Generated publication plots and figures
│   ├── learning_curves.png        # Training dynamics
│   ├── pareto_front_analysis.png  # Multi-objective Pareto front
│   └── pareto_front_v4.png        # Final V4 breakthrough plot
│
├── docs/                          # Detailed academic documentation
│   ├── REPORT.md                  # Master report with Bianchi theory, math, & findings
│   └── IMPROVEMENTS.md            # SOTA extensions (MAPPO, Wi-Fi 6/7, non-saturated)
│
└── tests/                         # Automated unit testing suite
    ├── __init__.py
    ├── test_metrics.py            # Validation of Jain's fairness and edge cases
    ├── test_envs.py               # Gymnasium reset/step and carrier sense freezing tests
    └── test_agents.py             # Baseline BEB mapping and DQN forward tests
```

---

## ⚡ Quickstart & Installation

### 1. Prerequisites & Environment Setup
Clone the repository and install the dependencies:

```bash
# Clone the repository
git clone https://github.com/your-username/CSMA-CA-Project.git
cd CSMA-CA-Project

# (Recommended) Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Run the IEEE 802.11 BEB Baseline
Run standard CSMA/CA without reinforcement learning:

```bash
python main.py baseline --nodes 10 --steps 50000
```

### 3. Train the Cooperative MARL Agent (V4)
Train the Deep Q-Network on the cooperative environment with real carrier sense physics:

```bash
python main.py train --version v4 --episodes 300 --steps 1000 --eval-steps 50000
```
*Trained weights are automatically saved to `models/dqn_csma_v4.pth` and training curves to `results/learning_curves_v4.png`.*

### 4. Evaluate and Benchmark Models
Run a comprehensive side-by-side benchmark comparing baseline against all trained models:

```bash
python main.py evaluate --all
```

### 5. Generate Pareto Frontier Trade-Off Figures
Generate the high-resolution multi-objective Pareto analysis plot:

```bash
python main.py plot --v4-tx 19100 --v4-coll 8.5 --save-path results/pareto_front_v4.png
```

---

## 🔬 Scientific Methodology & Iterative Evolution

### Mathematical Background
In slotted CSMA/CA, transmission attempts occur when a station's backoff counter reaches zero ($b = 0$). Under standard Bianchi model dynamics:
* If 1 station transmits: **Success** (channel occupied for $T_s$).
* If $>1$ stations transmit: **Collision** (destructive interference for $T_c$).
* If 0 stations transmit: **Idle slot** ($\sigma$).

### The Architectural Dilemma Across Generations

1. **V1 (Conservative RL):** Rewards $+1$ on success, $-1$ on collision. Agents discover that avoiding transmissions entirely minimizes collision penalties (*Risk-Aversion Collapse* $\to 6,895$ packets).
2. **V2 (Aggressive RL):** High success reward ($+10$), collision penalty ($-1$), idle penalty ($-0.1$). Agents turn hyper-aggressive ($CW=16$), inducing severe collisions ($27.33\%$).
3. **V3 (Channel History Expansion):** Adds a 5-step rolling channel history buffer to the state vector ($6$ dimensions). Overcomes partial observability, but remains trapped on the selfish Pareto curve.
4. **V4 (Cooperative MARL & Real CSMA Physics):**
   * **Carrier Sense Countdown Freezing:** When the channel is busy ($S_{chan}=1$), waiting stations **freeze** their countdown timers. Countdown only decrements when the channel is sensed idle.
   * **Cooperative Reward Shaping:** Non-interfering waiting stations receive a $+2.0$ social welfare reward when another station transmits successfully ("reward for polite deferral"). Colliding stations receive $-2.0$. Idle slots receive $-0.05$.

---

## 🧪 Running Unit Tests

Run the built-in test suite to verify environment dynamics, agent policies, and metric edge cases:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📚 Key Documents

* 📄 **[Full Academic Report (docs/REPORT.md)](docs/REPORT.md):** Complete technical report with Bianchi Markov chain modeling, mathematical proofs, experimental results, and Pareto trade-off analysis.
* 🚀 **[Future Work Roadmap (docs/IMPROVEMENTS.md)](docs/IMPROVEMENTS.md):** Detailed technical roadmap covering MAPPO, continuous action spaces (SAC/DDPG), IEEE 802.11ax/be Wi-Fi 6/7 OFDMA scheduling, non-saturated Poisson traffic, and ns-3 co-simulation.

---

## 📜 License & Citation

Distributed under the MIT License. Developed for the **Autonomous Networking** MSc course at Sapienza University of Rome.
