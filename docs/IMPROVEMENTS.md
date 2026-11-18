# Future Work & Suggested Improvements Roadmap: CSMA/CA Multi-Agent Reinforcement Learning

This document outlines architectural, algorithmic, and networking enhancements designed to extend the CSMA/CA MARL project into a publication-ready or production-grade autonomous networking system.

---

## 1. Algorithmic & Learning Architecture Enhancements

### 1.1 Contextual Bandits (LinUCB & Neural Bandits)
* **Current State:** The project now includes a **Decentralized Discounted UCB1 (D-UCB1)** agent that successfully optimizes steady-state arm selection ($CW \in \{16, 32, 64, 128\}$) without observing state history.
* **Proposed Enhancement:** Transition from stateless MAB to **Contextual Bandits (LinUCB / Neural Contextual Bandits)**:
  - Model expected arm payoff as a linear or shallow neural function of immediate local channel features:
    $$r_t(a) \approx \theta^T \phi(o_t, a)$$
  - Offers a lightweight intermediate model between stateless bandits and deep Q-learning, achieving sublinear regret with minimal computational overhead.

### 1.2 Multi-Agent PPO (MAPPO) with Centralized Training & Decentralized Execution (CTDE)
* **Current Limitation:** Independent Deep Q-Networks (IDQN) treat concurrent multi-agent environmental transitions as a non-stationary environment, which can destabilize Q-learning convergence under larger station populations ($N > 20$).
* **Proposed Enhancement:** Transition to **MAPPO (Multi-Agent Proximal Policy Optimization)**:
  - **Centralized Critic:** Evaluates a value function $V(s_{global})$ conditioned on global network state (aggregate backlog, total contending stations, channel utilization).
  - **Decentralized Actor:** Evaluates a policy $\pi(a_i | o_i)$ conditioned strictly on local station observations.
  - Guarantees monotonic policy improvement and theoretical stability in cooperative multi-agent games.

### 1.3 Continuous Contention Window Control (SAC / DDPG)
* **Current Limitation:** The action space is discretized into four discrete powers of two: $CW \in \{16, 32, 64, 128\}$.
* **Proposed Enhancement:** Implement **Soft Actor-Critic (SAC)** or continuous PPO to output a continuous contention multiplier:
  $$\alpha_t^i \in [1.0, 8.0] \implies CW_t^i = \text{round}(16 \times \alpha_t^i)$$
  or directly predict backoff slot selection probabilities, enabling ultra-fine-grained channel adaptation without artificial power-of-two quantization.

### 1.4 Value Factorization (QMIX / VDN)
* **Current Limitation:** Cooperative reward shaping in V4 relies on heuristic reward injection ($+2.0$ for waiting nodes when another node succeeds).
* **Proposed Enhancement:** Implement **QMIX**, which factorizes the joint action-value function $Q_{tot}(\mathbf{s}, \mathbf{a})$ through a monotonic mixing network:
  $$\frac{\partial Q_{tot}}{\partial Q_i} \ge 0, \quad \forall i$$
  This allows individual stations to learn optimal decentralized actions that maximize true global network utility without manual reward hacking.

### 1.5 Recurrent Memory (DRQN / GRU / Attention-Based Temporal Encoders)
* **Current Limitation:** Channel state memory in V3/V4 is a fixed-length FIFO circular buffer ($H=5$).
* **Proposed Enhancement:** Replace the MLP with a **Gated Recurrent Unit (GRU)** or **Transformer encoder** to learn variable-length temporal dependencies, capturing long-term periodic traffic patterns and transient bursts.

---

## 2. Realistic Physical Layer & Network Modeling

### 2.1 Non-Saturated Traffic & Packet Queue Dynamics
* **Current Limitation:** Nodes are modeled under infinite backlog (saturation), meaning every node always has a packet ready to transmit in every slot.
* **Proposed Enhancement:**
  - Equip each node with a finite FIFO packet buffer of capacity $B$.
  - Model packet arrivals using stochastic processes:
    - **Poisson Arrival Process:** $\lambda_i$ packets per second.
    - **Bursty / Markov-Modulated Poisson Process (MMPP):** Alternating ON/OFF periods to simulate video streaming or HTTP transactions.
  - Track **packet latency**, **jitter**, and **queue drop rates** alongside throughput.

### 2.2 Dynamic Station Populations (Online Churn & Runtime Mobility)
* **Current State:** Scalability across static populations ($N \in \{5, 10, 20, 30, 50\}$) is now fully implemented in `scripts/scalability.py` via Zero-Shot Transfer and per-density Retraining.
* **Proposed Enhancement:** Transition to **dynamic online churn** within the same episode:
  - Introduce stochastic Poisson-distributed station arrival and departure events:
    $$N(t) \sim \text{Poisson}(\lambda_{arrival}) - \text{Poisson}(\mu_{departure})$$
  - Active nodes $N(t)$ fluctuate unpredictably during an ongoing transmission episode (e.g. oscillating between 4 and 45 nodes).
  - Benchmark the convergence speed and transient throughput dips of V4 and Bandit policies under sudden traffic surges without episode resets.

### 2.3 Spatial Topology, Hidden & Exposed Terminals
* **Current Limitation:** All nodes belong to a single collision domain (everyone can hear everyone).
* **Proposed Enhancement:**
  - Place stations on a 2D Euclidean coordinate plane $(x_i, y_i)$.
  - Calculate distance-dependent Signal-to-Interference-plus-Noise Ratio (SINR):
    $$\text{SINR}_i = \frac{P_{tx} d_{i, AP}^{-\alpha}}{\sum_{j \ne i} P_{tx} d_{j, AP}^{-\alpha} + N_0}$$
  - Simulate the **Hidden Terminal Problem** (stations unable to sense each other's carrier, causing collisions at the Access Point) and the **Exposed Terminal Problem** (unnecessary deferral due to spatial isolation).
  - Implement and evaluate the IEEE 802.11 **RTS/CTS (Request to Send / Clear to Send)** reservation handshake.

### 2.4 Radio Fading & Packet Capture Effect
* **Current Limitation:** Any overlapping transmission results in guaranteed corruption for all colliding stations.
* **Proposed Enhancement:**
  - Incorporate Rayleigh/Rician channel fading.
  - Model the physical **Capture Effect**, where an Access Point successfully decodes a significantly stronger packet despite concurrent interfering transmissions if $\Delta \text{Power} > \text{Capture Threshold}$ (typically 3–6 dB).

---

## 3. Next-Generation Wi-Fi Standards & Protocols

### 3.1 Quality of Service (QoS) — IEEE 802.11e EDCA
* **Concept:** Real networks handle heterogeneous traffic with conflicting latency and throughput requirements.
* **Implementation:** Implement **Enhanced Distributed Channel Access (EDCA)** with four prioritized Access Categories:
  1. `AC_VO` (Voice): $CW_{\min}=7, CW_{\max}=15, AIFS=2$
  2. `AC_VI` (Video): $CW_{\min}=15, CW_{\max}=31, AIFS=2$
  3. `AC_BE` (Best Effort): $CW_{\min}=15, CW_{\max}=1023, AIFS=3$
  4. `AC_BK` (Background): $CW_{\min}=15, CW_{\max}=1023, AIFS=7$
  Train a multi-objective reinforcement learning agent to dynamically modulate AIFS and backoff boundaries per traffic class.

### 3.2 Wi-Fi 6/7 Features (IEEE 802.11ax / 802.11be)
* **OFDMA Resource Unit (RU) Scheduling:** Reinforcement learning agents allocate orthogonal frequency subcarriers rather than competing purely in the time domain.
* **Target Wake Time (TWT):** Train agents to negotiate scheduled wake/sleep intervals, minimizing active carrier sensing for energy-constrained IoT devices.

### 3.3 Energy Efficiency & Green Wireless Networking
* **Concept:** Wireless transceivers consume substantially different power across operational states:
  $$P_{tx} \approx 1.5\,\text{W}, \quad P_{rx} \approx 1.0\,\text{W}, \quad P_{idle} \approx 0.8\,\text{W}, \quad P_{sleep} \approx 0.05\,\text{W}$$
* **Implementation:** Augment the reward function with energy penalties:
  $$r_t^i = r_{\text{throughput}} - \lambda \cdot E_t^i$$
  optimizing the **Energy Efficiency Metric** ($\text{Bits delivered per Joule}$).

---

## 4. Software Engineering & Infrastructure Upgrades

| Enhancement | Current State | Target Future State |
| :--- | :--- | :--- |
| **Stateless Baselines** | Decentralized D-UCB1 Multi-Armed Bandit implemented | Contextual Bandits (LinUCB / Neural Bandits) |
| **Analytical Validation** | Exact Bianchi (2000) 2D Markov model solver | Non-saturated Bianchi-Tinnirello queueing model |
| **Scalability Stress-Test** | Implemented (`scripts/scalability.py` for $N \in [5, 50]$) | Online runtime Poisson churn and mobile spatial nodes |
| **Gymnasium Registration** | Manual class instantiation | `gym.make("CSMA-v4", num_nodes=10)` via `gym.register` |
| **Vectorized Simulation** | Single-threaded sequential stepping | `gymnasium.vector.AsyncVectorEnv` with multi-core parallel simulation |
| **Experiment Tracking** | Matplotlib publication PNGs (Pareto & Scalability) | Real-time **Weights & Biases (W&B)** and **TensorBoard** dashboards |
| **Testing & CI/CD** | Automated unit tests (`test_metrics`, `test_envs`, `test_agents`) | Automated GitHub Actions CI running `pytest`, `ruff`, and `mypy` |
| **Sim-to-Real Transfer** | Python discrete-event sim | Direct integration with **ns-3 (Network Simulator 3)** via `ns3-gym` |

---

## 5. Suggested Priority Roadmap

1. **Short-Term (High Impact / Low Complexity):**
   - Implement Contextual Bandits (LinUCB) conditioned on local channel state.
   - Register the environment into official Gymnasium registry (`gym.register`).
   - Add non-saturated Poisson packet arrivals and buffer delay metrics.

2. **Medium-Term (Research Value):**
   - Replace IDQN with MAPPO (Centralized Critic / Decentralized Actor).
   - Implement online runtime station churn (fluctuating node counts mid-episode).
   - Implement distance-dependent path loss and the hidden terminal topology.

3. **Long-Term (Master Thesis / Paper Publication):**
   - Co-simulation with ns-3 / ns3-gym to validate against standard IEEE 802.11ax physical and MAC layer implementations.
   - Hardware prototype testing using Software Defined Radios (USRP / OpenWiFi).
