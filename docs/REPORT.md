# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

---

## Abstract

This project investigates autonomous medium-access optimization for IEEE 802.11 **CSMA/CA** by replacing the rigid **Binary Exponential Backoff (BEB)** rule for Contention Window ($CW$) selection with decentralized learning agents. Three paradigms are evaluated by combining **Analytical Modeling** (Bianchi's 2000 Markov chain solver and theoretical capacity ceiling $S^*$) and **Discrete Slotted Simulation** on a unified 802.11 MAC/PHY simulator: standard IEEE 802.11 BEB ($CW_{\min}=16, CW_{\max}=1024, m=6$), four stateless **Multi-Armed Bandits (MAB)**, and four iterations of parameter-shared **Deep Q-Networks (V1–V4)**.

Evaluated in steady state across **$n = 30$ independent seeds** (`42..71`, $50{,}000$ total virtual slots per run (discarding the first $1{,}000$ slots as transient warm-up to leave $49{,}000$ steady-state slots)) with **$95\%$ confidence intervals**, the cooperative MARL variant **V4** achieves normalized throughput $S = 0.5099 \pm 0.0007$ ($+1.65\%$ over empirical BEB, reaching $94.6\%$ of Bianchi's theoretical ceiling $S^* = 0.5391$) and collision rate $6.86\% \pm 0.11\%$ at $N=10$ (outperforming empirical BEB $0.5017 \pm 0.0006$ and $21.31\% \pm 0.10\%$ collisions with non-overlapping 95% CIs across all primary metrics, cutting collisions by **$-67.8\%$** relative), reducing mean packet MAC access delay to $392.2 \pm 0.5$ slots (vs. $397.4 \pm 0.6$ slots; P95 $= 804.0$ vs. $1213.0$) and reaching Jain's Fairness $= 0.9995 \pm 0.0001$ (vs. $0.9890 \pm 0.0016$) with **$0\text{ bytes}$** of signaling overhead, **$19.02\text{ KB}$** memory footprint, and **$66.1\,\mu\text{s}$** per-station CPU inference latency. Across zero-shot density scaling ($N \in [5, 10, 20, 30, 50]$, 30 seeds), V4 trained at $N=10$ strictly dominates both BEB and D-UCB1 across all medium-to-ultra-dense topologies ($N=20$: $0.5189$ vs. $0.4706$; $N=30$: $0.4984$ vs. $0.4503$; $N=50$: $0.4381$ vs. $0.4221$) while revealing two principled boundaries: low-load conservatism at $N=5$ ($0.4506$) and discrete action-cap saturation ($CW_{\max}=128$) relative to Bianchi's $CW^* \approx 389$ ($\approx 360$ closed-form) at $N=50$. Complementary **$n = 30$ seed experiments** (`seeds 42..71`) further benchmark all paradigms against a **fairly tuned static rule (`CW=64`)**, structural ablations (`BEB Capped` $m=3$ and `Tabular Q-Learning` $224 \times 4$), and **Bianchi's analytical ceiling ($S^* = 0.5391$)**, showing that while static tuning ($S = 0.5236 \pm 0.0012$) or exact tabular Q-learning ($S = 0.5220 \pm 0.0009$) maximizes raw throughput when $N=10$ is stationary and known a priori (vs. V4's $6.87\% \pm 0.12\%$ collisions), under abrupt non-stationary traffic surges ($N: 5 \to 25 \to 10$) context-aware **V4 takes 1st place overall ($S = 0.4985 \pm 0.0008$)**, outperforming BEB ($0.4931 \pm 0.0006$), static `CW=64` ($0.4830 \pm 0.0008$), and stateless D-UCB1 ($0.4343 \pm 0.0013$).


---

## 1. Executive Summary & Performance Evaluation Methodology

In dense Wireless Local Area Networks (WLANs), the legacy **Carrier Sense Multiple Access with Collision Avoidance (CSMA/CA)** protocol governed by the **Distributed Coordination Function (DCF)** exhibits throughput degradation, channel airtime wastage, and packet collisions under saturated traffic. At the core of standard DCF lies the **Binary Exponential Backoff (BEB)** mechanism, an uncoordinated, stateless heuristic that doubles the Contention Window ($CW$) upon each collision up to $CW_{\max} = 1024$ ($m = 6$ stages) and resets it to $CW_{\min} = 16$ upon a single successful transmission.

### 1.1 Selection of Evaluation Techniques (Analytical + Simulation)

In network performance evaluation, three primary methodologies exist: *analytical modeling*, *simulation*, and *physical measurement*. Guided by the selection criteria of **controllability**, **repeatability**, **statistical accuracy**, and **analytical tractability**, we integrate **Analytical Modeling** and **Discrete Slotted Simulation**, while omitting physical hardware measurement:

* **Exclusion of Physical Measurement:** Per-slot $CW$ adaptation requires invasive firmware/mac80211 driver modifications, prevents isolating up to $N = 50$ saturated stations from external RF interference, and precludes exact seed-matched comparisons across algorithmic variants.
* **Complementary Role of Analytical Modeling & Simulation:** Bianchi's (2000) 2D Markov chain model provides exact closed-form validation for stationary memoryless BEB and establishes the theoretical capacity bound $S^*$, but becomes analytically intractable when $CW$ depends on non-Markovian channel history ($H_5$) and simultaneous multi-agent value learning—where discrete-event slotted simulation (`CSMAEnv`) is indispensable.

### 1.2 Metric Selection Criteria & Statistical Protocol

Metrics were chosen to satisfy **non-redundancy**, **completeness**, and **low variability**:

* **Non-Redundancy:** Normalized Airtime Throughput ($S$) measures physical channel efficiency, whereas Per-Packet MAC Access Delay ($D_k$) directly measures packet-level queueing/contention latency from head-of-line arrival to ACK reception.
* **Completeness & Skew-Aware Statistics:** Because packet access delays are strongly right-skewed (Coefficient of Variation $\text{CoV} = \sigma / \mu = 3.49$ for BEB), we report **Mean $\pm \text{CI}_{95}$**, **Median (P50)**, **5th/95th Percentiles (P05/P95)**, and the full **Empirical CDF**, alongside collision rate, Jain's fairness index, and **RL-specific protocol metrics** (convergence episode $t^*$, exploration cost, behavioral vs. numerical convergence, memory/latency footprint, control overhead, and hyperparameter sensitivity).
* **Note on Energy Metrics:** Energy consumption and network lifetime are deliberately out of scope: the simulator abstracts the radio PHY layer, and the project's focus is on MAC contention efficiency (throughput, collisions, delay, fairness) under saturated traffic. RL control overhead is instead measured in memory footprint (19.02 KB), inference latency (66.1 µs), and signaling bytes (0).
* **Transient Removal & Statistical Significance:** Whenever a run spans at least $5{,}000$ virtual slots (`max_steps >= 5000`), `CSMAEnv` automatically discards the first **$1{,}000$ slots** as a warm-up transient (`warmup_steps = 1000`), resetting packet counters, elapsed airtime, and delay arrays before recording steady-state metrics over the remaining $49{,}000$ slots (or $29{,}000$ slots in the $30{,}000$-slot `--experiments` suite). All multi-seed benchmarks, non-stationary shifts, and $\gamma$/$\varepsilon$ ablations execute across **$n = 30$ independent seeds** (`42..71`). Mean values are reported with Student-$t$ **95% confidence intervals** ($t_{0.975, 29} = 2.045$) and verified via the **95% CI Non-Overlap Test**.

Through comparative evaluation on unified IEEE 802.11 physical airtime models ($T_s = 30$, $T_c = 26$, $T_{\text{payload}} = 20$, $\sigma = 1$) and mathematical validation against **Bianchi's (2000) analytical 2D Markov chain model**, we demonstrate:

1. **IEEE 802.11 DCF Standard BEB ($CW_{\min}=16, CW_{\max}=1024, m=6$):** Delivers a 30-seed steady-state empirical collision rate of **$21.31\% \pm 0.10\%$** and normalized throughput $S = 0.5017 \pm 0.0006$ at $N=10$, closely tracking Bianchi's analytical collision prediction ($22.47\%$) and $S = 0.5084$.
2. **Stateless Multi-Armed Bandits (Greedy, $\epsilon$-Greedy, Optimistic Init, D-UCB1):** Operating strictly on local MAC-layer `ACK` vs. `ACK Timeout` outcomes without channel history across $n = 30$ seeds, **Discounted UCB1** achieves $S = 0.5119 \pm 0.0009$ ($18.30\% \pm 0.19\%$ collisions) at fixed $N=10$ by learning a balanced $CW$ mix, whereas *Pure Greedy* suffers severe channel capture (Fairness $= 0.8131 \pm 0.0320$) and *Optimistic Initial Values* over-selects aggressive windows ($31.49\% \pm 2.17\%$ collisions). However, stateless D-UCB1 degrades sharply at high station densities (**$S = 0.1733$ at $N=50$**) and under abrupt traffic surges ($S = 0.4343$ under $N: 5 \to 25 \to 10$) due to the lack of temporal carrier sensing.
3. **V1 through V3 Deep RL Exploration:** Illustrates the behavioral progression across iterative state and reward designs on 30 seeds at $N=10$: conservative collision suppression in V1 ($7.32\% \pm 0.13\%$ collisions, $S = 0.5140 \pm 0.0007$), unaligned win-incentive *Tragedy of the Commons* in V2 ($33.45\% \pm 0.08\%$ collisions, $S = 0.4407 \pm 0.0005$), and history-augmented contention without cooperative rewards in V3 ($26.02\% \pm 0.11\%$ collisions, $S = 0.4782 \pm 0.0007$).
4. **V4 Cooperative MARL with Physical Carrier Sensing:** At $N=10$ (30 seeds), V4 achieves **$S = 0.5099 \pm 0.0007$** ($+1.65\%$ over empirical BEB, reaching $94.6\%$ of $S^*$), cuts collisions by **$-67.8\%$** relative ($6.86\% \pm 0.11\%$), lowers mean packet access delay to **$392.2 \pm 0.5$ slots** ($-1.3\%$; P95 $= 804.0$ vs. $1213.0$), and achieves **Jain's Fairness Index = $0.9995 \pm 0.0001$** (vs. $0.9890 \pm 0.0016$) with **$0\text{ bytes}$** of signaling overhead, **$19.02\text{ KB}$** model size, and **$66.1\,\mu\text{s}$** per-station CPU inference latency.
5. **Scalability, Zero-Shot Generalization & Non-Stationary Regime Adaptation:** Across $n = 30$ seeds per density, V4 trained strictly on $N=10$ outperforms BEB and D-UCB1 across all dense regimes ($N=20$: $0.5189$ vs. $0.4706$; $N=30$: $0.4984$ vs. $0.4503$; $N=50$: $0.4381$ vs. $0.4221$) while preserving near-perfect equity ($\ge 0.9971$). Under dynamic regime shifts ($N: 5 \to 25 \to 10$, 30 seeds), context-aware V4 ($S = 0.4985 \pm 0.0008$) takes **1st place overall**, outperforming BEB ($0.4931 \pm 0.0006$), static `CW=64` ($0.4830 \pm 0.0008$), and stateless D-UCB1 ($0.4343 \pm 0.0013$).

---

## 2. Theoretical Background & Mathematical Problem Formulation

### 2.1 IEEE 802.11 DCF & Binary Exponential Backoff (BEB)

In slotted CSMA/CA, channel time is discretized into slot times $\sigma$. Before transmitting a frame, a station senses the channel:

- If the medium is sensed idle for a **DCF Interframe Space (DIFS)**, the station draws a discrete random backoff counter uniformly in $\{0, 1, \dots, CW - 1\}$:
  $$b \sim \mathcal{U}\{0, 1, \dots, CW - 1\}$$
  matching Bianchi's analytical expectation $\mathbb{E}[b] = (CW - 1)/2$.
- While the medium stays idle, the backoff timer decrements by 1 each slot time $\sigma$.
- **Carrier Sense Freezing:** If the medium becomes busy ($channel\_status = 1$), the station **freezes** its backoff timer and resumes countdown only after the channel is sensed idle again.
- When $b = 0$, the station transmits.
- If two or more stations reach $b=0$ in the exact same slot, their transmissions collide, corrupting both frames.
- Under standard IEEE 802.11 DCF BEB:
  $$CW = \begin{cases} CW_{\min}, & \text{on successful ACK} \\ \min(2 \times CW, CW_{\max}), & \text{on collision/timeout} \end{cases}$$
  with $CW_{\min} = 16$ and $CW_{\max} = 1024$ ($m = 6$ backoff doubling stages).

### 2.2 Physical Airtime Accounting & Normalized Throughput $S$

In real wireless channels, a discrete slot is not of constant duration. An idle backoff slot lasts $\sigma$, whereas a transmission occupies multi-slot airtime:

- **Idle backoff slot:** $\sigma = 1.0$ (e.g., $9\,\mu\text{s}$ in IEEE 802.11a/g).
- **Useful Data Payload Duration:** $T_{\text{payload}} = 20.0$ slots.
- **Successful Transmission Duration ($T_s$):**
  $$T_s = \text{DIFS} + T_{\text{header}} + T_{\text{payload}} + \text{SIFS} + T_{\text{ACK}} = 30.0\,\text{slots}$$
- **Collision Duration ($T_c$):**
  $$T_c = \text{DIFS} + T_{\text{header}} + T_{\text{payload}} + T_{\text{ACK\_Timeout}} = 26.0\,\text{slots}$$
  *(consumes nearly the same airtime as a successful frame, but yields zero useful data).*

The **Normalized Physical Throughput $S$** is the fraction of total elapsed channel time dedicated to transmitting useful payload bits:
$$S = \frac{\sum_{i=1}^{N_{\text{success}}} T_{\text{payload}}}{T_{\text{elapsed}}}$$
while the **Channel Service Interval** is $T_{\text{elapsed}} / N_{\text{success}} = 20.0 / S$, and the **Per-Packet MAC Access Delay** $D_k$ measures the individual waiting slots experienced by each delivered frame $k$ from head-of-line arrival to ACK completion (yielding $\mathbb{E}[D_k] \approx N \cdot (20.0 / S)$ under symmetric saturated contention).

### 2.3 Bianchi's (2000) Analytical DCF Model & Theoretical Upper Bound

In Bianchi's seminal 2D Markov chain model for saturated IEEE 802.11 DCF, each station transmits in a randomly chosen virtual slot with stationary probability $\tau$:
$$\tau = \frac{2(1 - 2p)}{(1 - 2p)(W + 1) + pW(1 - (2p)^m)}$$
where $W = CW_{\min} = 16$, $m = 6$ ($CW_{\max} = 1024$), and $p$ is the conditional collision probability perceived by a transmitting station:
$$p = 1 - (1 - \tau)^{N - 1}$$

Our framework implements an exact numerical bisection solver for the non-linear fixed point $f(p) = p - [1 - (1 - \tau(p))^{N-1}] = 0$. Given the fixed-point transmission probability $\tau^*$, the slot transmission and success probabilities are:
$$P_{tr} = 1 - (1 - \tau^*)^N, \quad P_s = \frac{N \tau^* (1 - \tau^*)^{N-1}}{P_{tr}}$$
The analytical normalized saturation throughput is given by:
$$S = \frac{P_{tr} P_s T_{\text{payload}}}{(1 - P_{tr})\sigma + P_{tr} P_s T_s + P_{tr}(1 - P_s) T_c}$$

**Theoretical Optimal Bound ($S^*$):** Maximizing $S(\tau)$ analytically over all $\tau \in (0, 1)$ yields the unconstrained slotted random-access capacity ceiling:
$$\tau^*(N) \approx \frac{1}{N \sqrt{T_c / (2\sigma)}}$$
For $N=10$ stations, numerical optimization gives $\tau^* = 0.0265$ (corresponding to an ideal static window $CW^* = \frac{2}{\tau^*} - 1 \approx 74.5$) and the theoretical ceiling **$S^* = 0.5391$**, with an event collision rate of **$11.64\%$** (and conditional station collision probability $p^* = 1 - (1 - \tau^*)^{N-1} = 21.45\%$)—lower than BEB's operating point ($22.47\%$ event collision rate), though non-zero: the theoretical ceiling is achieved by moderating collisions while keeping the channel busy with useful payloads, rather than eliminating collisions via excessive idleness.

---

## 3. Learning Agent Architectures & 7-Step MDP Formulation

### 3.1 Seven-Step RL Protocol Design Formulation

Following the structured RL protocol design methodology, the autonomous CSMA/CA control problem is formalized as a decentralized Markov Decision Process (CTDE training, decentralized execution):

| Design Step | Formal Specification in `CSMAEnv` / `DQNAgent` |
| :--- | :--- |
| **1. Control Knob** | Station-level Contention Window $CW_i \in \{16, 32, 64, 128\}$ sampled upon packet completion/collision ($b \sim \mathcal{U}\{0, \dots, CW_i-1\}$), leaving IEEE 802.11 carrier-sense freezing intact. |
| **2. Agent** | Parameter-shared Independent Deep Q-Network (`DQNAgent`, $4{,}868$ parameters, $19.02\text{ KB}$, $66.1\,\mu\text{s}$/station) deployed locally at each station with $0\text{ bytes}$ inter-node signaling. |
| **3. State Space ($\mathcal{S}$)** | 6D local observation $o_t^i = [h_{t-4}, h_{t-3}, h_{t-2}, h_{t-1}, h_t, c_{\text{coll}}^i]$, combining the 5-slot binary channel occupancy history $H_5 \in \{0,1\}^5$ with station $i$'s consecutive collision counter $c_{\text{coll}}^i$. |
| **4. Action Space ($\mathcal{A}$)** | Discrete 4-arm action $a_t^i \in \{0, 1, 2, 3\} \mapsto CW_i \in \{16, 32, 64, 128\}$. |
| **5. Reward Function ($R$)** | Cooperative congestion-aware shaping (V4, with $f_{\text{busy}} = \frac{1}{5}\sum_{k=1}^5 H_{5,k}$): $+5.0 + 2.0\,f_{\text{busy}}$ (own ACK), $+2.0$ (polite deferral during peer ACK), $-2.0 - 2.5\,f_{\text{busy}}$ (collision), $0.0$ (deferral during collision), $-0.05$ (idle slot). |
| **6. RL Algorithm** | Value-based off-policy Deep Q-Learning with Experience Replay ($|\mathcal{D}| = 20{,}000$), periodic Target Network sync, and $\varepsilon$-decreasing exploration ($1.0 \to 0.05$ during training, $\varepsilon = 0$ at evaluation). |
| **7. Evaluation** | Multi-seed statistical benchmarks ($n=30$ seeds, 95% CIs) against IEEE 802.11 BEB ($m=6$), a fairly tuned static baseline (`CW=64`), stateless MABs, and Bianchi's analytical ceiling $S^*$, plus a hand-worked 2-node analytical trace (`tests/test_tiny_case_hand.py`). |

### 3.2 Decentralized Stateless Multi-Armed Bandits (MAC-Layer Feedback)

To bridge static heuristics (BEB) and context-aware MARL (DQN), we implement four decentralized Multi-Armed Bandit controllers (`src/csma_rl/agents/mab_agent.py`), equivalent to single-state tabular Q-learning ($|\mathcal{S}| = 1$, $\gamma = 0$). Crucially, these agents operate purely on **physical MAC-layer feedback** emitted by `CSMAEnv` (`tx_outcomes`: $+1$ on MAC `ACK`, $-1$ on `ACK Timeout`) without inspecting RL rewards or shared channel history.

Each station $i$ treats the four Contention Window sizes $a \in \{0, 1, 2, 3\} \mapsto CW \in \{16, 32, 64, 128\}$ as bandit arms. Upon completing a packet contention after $\Delta t_{\text{wait}}$ physical slots, the station computes a local MAC utility:
$$U_i(a) = \mathbb{I}[\text{ACK}] \cdot (+1.0) + \mathbb{I}[\text{Timeout}] \cdot (-1.5) - \lambda_{\text{delay}} \cdot \frac{\Delta t_{\text{wait}}}{30.0}$$
and updates its discounted sample-average value estimate ($\gamma_{\text{mab}} = 0.985$) to track non-stationary multi-agent contention:
$$N_i(k) \leftarrow \gamma_{\text{mab}} N_i(k) + \mathbb{I}[k = a], \qquad Q_i(a) \leftarrow Q_i(a) + \frac{1}{N_i(a)} \left(U_i(a) - Q_i(a)\right)$$

We compare four canonical arm-selection strategies:

1. **Pure Greedy ($Q_0 = 0.0, \epsilon = 0.0$):** Always selects $\arg\max_a Q_i(a)$ with uniform random tie-breaking.
2. **Constant $\epsilon$-Greedy ($\epsilon = 0.10$):** Explores a random $CW$ arm with fixed probability $\epsilon = 0.10$ to continuously probe non-stationary traffic conditions.
3. **Optimistic Initial Values ($Q_0 = +2.0 > U_{\max}, \epsilon = 0.0$):** Forces an initial deterministic sweep across all four $CW$ arms before settling into greedy exploitation.
4. **Discounted UCB1 ($c = 1.4$):** Balances estimated value and epistemic uncertainty via:
   $$\text{UCB}_i(a) = Q_i(a) + c \sqrt{\frac{\ln \max(\sum_k N_i(k), 1.0)}{N_i(a)}}$$

### 3.3 Deep Q-Networks with Parameter Sharing (IDQN)

For stateful, context-aware reinforcement learning, all $N$ stations share a single policy network $\theta$ (`6 -> 64 -> 64 -> 4` MLP, **$4{,}868$ trainable parameters**, **$19.02\text{ KB}$** in FP32, **$66.1\,\mu\text{s}$** per-station CPU inference latency), executing decentralized inferences based on local observations:
$$a_t^i = \arg\max_{a} Q(o_t^i, a; \theta)$$
Experiences $(o_t^i, a_t^i, r_t^i, o_{t+1}^i, d_t)$ are pooled into a centralized Replay Buffer $\mathcal{D}$ of capacity $20{,}000$. Optimization minimizes the Mean Squared Bellman Error:
$$\mathcal{L}(\theta) = \mathbb{E}_{\mathcal{D}} \left[ \left( r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2 \right]$$
Parameter sharing keeps memory complexity constant ($O(1)$ network regardless of $N$) while preserving fully decentralized execution at inference time with **$0\text{ bytes}$** of inter-station control messaging.

```text
       +-------------------------------------------------------------+
       |             CENTRALIZED EXPERIENCE REPLAY MEMORY             |
       +-------------------------------------------------------------+
              ^                       ^                       ^
              | Push experience       | Push experience       | Push experience
       +--------------+        +--------------+        +--------------+
       | Station 0    |        | Station 1    |        | Station N-1  |
       | Obs: o_t^0   |        | Obs: o_t^1   |        | Obs: o_t^N-1 |
       +--------------+        +--------------+        +--------------+
              ^                       ^                       ^
              | Local inference       | Local inference       | Local inference
              +-----------------------+-----------------------+
                                      |
                         +-------------------------+
                         |  SHARED POLICY NETWORK  |
                         |   DQN Parameter Sharing |
                         +-------------------------+
```

---

## 4. Iterative Model Evolution & Training Dynamics

| Model Variant | Paradigm | State Dimension | Reward / Utility Formulation | Carrier Sense Freezing |
| :--- | :--- | :---: | :--- | :---: |
| **Baseline (BEB)** | Heuristic | None | Standard BEB rules ($CW \in [16, 1024], m=6$) | Yes ($\Delta b = 0$ on busy) |
| **MAB Suite (4x)** | MAB (Stateless) | None | MAC ACK/Timeout minus physical delay | Yes |
| **V1 (Conservative)** | Deep RL | 2D: $[S_{\text{chan}}, C_{\text{coll}}]$ | $+1.0$ (Win), $-1.0$ (Coll), $0.0$ (Wait) | Yes (fair unified eval) |
| **V2 (Aggressive)** | Deep RL | 2D: $[S_{\text{chan}}, C_{\text{coll}}]$ | $+10.0$ (Win), $-1.0$ (Coll), $-0.1$ (Wait) | Yes (fair unified eval) |
| **V3 (History Window)** | Deep RL | 6D: $[H_5, C_{\text{coll}}]$ | $+5.0$ (Win), $-2.0$ (Coll), $-0.05$ (Wait) | Yes (fair unified eval) |
| **V4 (Cooperative MARL)**| Cooperative MARL | 6D: $[H_5, C_{\text{coll}}]$ | $+5.0 + 2.0\,f_{\text{busy}}$ (Win), **$+2.0$ (Polite Wait)**, $-2.0 - 2.5\,f_{\text{busy}}$ (Coll), $-0.05$ (Idle) | **Yes (DIFS bound $\{0, \dots, CW-1\}$)** |

### 4.1 Detailed Analysis of Behavioral Dynamics

#### 1. Baseline (BEB): The Memoryless Bottleneck

Standard BEB ($m=6$, up to $CW_{\max}=1024$) achieves $S = 0.5017 \pm 0.0006$ with a collision rate of $21.31\% \pm 0.10\%$ across 30 seeds at $N=10$. Because $CW$ resets to 16 immediately upon a single success, contending stations repeatedly re-enter high-contention states, creating chronic packet collisions and higher short-term variance across nodes (Fairness $= 0.9890 \pm 0.0016$).

#### 2. Stateless Multi-Armed Bandits: Exploration vs. Non-Stationarity

Without observing the channel history vector $H_5$, bandit strategies exhibit distinct multi-agent dynamics across $n = 30$ seeds:

- **Pure Greedy** locks onto the first successful arm ($CW=16$, selected $67.3\%$ of the time), causing asymmetric *channel capture* (Jain's Fairness drops to $0.8131 \pm 0.0320$, $S = 0.4461 \pm 0.0112$, $32.30\% \pm 2.09\%$ collisions).
- **Optimistic Initial Values** drives stations toward small contention windows ($67.7\%$ on $CW=16$, $23.2\%$ on $CW=32$), inflating collisions to $31.49\% \pm 2.17\%$ ($S = 0.4505 \pm 0.0116$, Fairness $= 0.8070 \pm 0.0326$).
- **Constant $\epsilon$-Greedy** prevents permanent lock-in via $10\%$ random exploration ($61.9\% / 24.8\% / 9.1\% / 4.2\%$), restoring fairness ($0.9834 \pm 0.0030$) and reaching $S = 0.4733 \pm 0.0025$ ($27.19\% \pm 0.51\%$ collisions).
- **Discounted UCB1** spreads selections smoothly across all windows ($37.6\% / 28.6\% / 20.7\% / 13.0\%$), approximating Bianchi's optimal mean window for $N=10$ ($S = 0.5119 \pm 0.0009$, $18.30\% \pm 0.19\%$ collisions, Fairness $= 0.9969 \pm 0.0005$). However, because it lacks real-time carrier sense history, it cannot defer effectively when $N$ increases.

#### 3. V1 & V2: Conservative vs. Aggressive Contention Profiles

In V1, symmetric collision/win penalties ($+1.0 / -1.0$) suppress collisions to $7.32\% \pm 0.13\%$ ($S = 0.5140 \pm 0.0007$, Fairness $= 0.9995 \pm 0.0001$), defining the peak-throughput point of the empirical Pareto frontier (`25.70 pkt/1,000 σ` across 30 seeds; `25.80 pkt/1,000 σ` and `7.04%` collisions at `seed=42`) with a median access delay of $385.0$ slots. Conversely, V2's unaligned $+10.0$ win incentive triggers a classic **Tragedy of the Commons** where stations greedily select $CW=16$, inflating collisions to $33.45\% \pm 0.08\%$ and degrading throughput to $S = 0.4407 \pm 0.0005$ across 30 seeds (`22.04 pkt/1,000 σ`; `22.14 pkt/1,000 σ` and `33.12%` collisions at `seed=42`).

#### 4. V3 (History Window): Uncoordinated Channel Awareness

V3 expands the observation space to the 6D channel-history state $H_5$ without V4's cooperative social-welfare shaping, mitigating collisions relative to V2 ($26.02\% \pm 0.11\%$, $S = 0.4782 \pm 0.0007$, Fairness $= 0.9995 \pm 0.0001$ across 30 seeds; `23.91 pkt/1,000 σ`; `24.11 pkt/1,000 σ` and `25.41%` collisions at `seed=42`, Median / P95 delay $= 347.0 / 1069.0$ slots).

#### 5. V4 (Cooperative MARL): Breaking the Pareto Barrier & Reward Shaping Rationale

V4 combines realistic DIFS-bounded carrier sense countdown freezing with a **social-welfare congestion-aware reward** modulated by the empirical busy-channel fraction $f_{\text{busy}} = \frac{1}{5}\sum_{k=1}^{5} H_{5,k} \in [0, 1]$:
$$r_t^i = \begin{cases} +5.0 + 2.0\,f_{\text{busy}}, & \text{if node } i \text{ transmits successfully} \\ +2.0, & \text{if node } i \text{ deferred while another node transmitted successfully} \\ -2.0 - 2.5\,f_{\text{busy}}, & \text{if node } i \text{ collided} \\ 0.0, & \text{if node } i \text{ deferred during collision} \\ -0.05, & \text{if channel is completely idle} \end{cases}$$

**Game-Theoretic Justification of V4 Reward Coefficients:**

- **Strict Preference Ordering ($+5.0 + 2.0 f_{\text{busy}} > +2.0 > 0.0 > -0.05 > -2.0 - 2.5 f_{\text{busy}}$):** Transmitting alone remains strictly preferable to deferring ($+5.0 > +2.0$), preventing underutilization. However, deferring during another station's successful transmission yields a substantial positive payoff ($+2.0$), transforming channel access from a zero-sum Prisoner's Dilemma into a cooperative coordination game.
- **Congestion-Scaled Deterrence ($f_{\text{busy}}$):** Scaling collision penalties up to $-4.5$ when the channel history is heavily occupied discourages aggressive $CW=16$ selections during bursts of contention, while rewarding clean capture of congested slots ($+7.0$).
- **Anti-Stagnation Shaping ($-0.05$ on idle slots):** A mild negative penalty when the medium is completely idle discourages all stations from simultaneously selecting $CW=128$, ensuring high channel utilization without triggering excessive contention.

### 4.2 Training Convergence & Learning Curve Analysis (V1–V4)

![V4 Cooperative MARL Training Dynamics](../results/learning_curves_v4.png)
*Figure 1: Training convergence of Method 4 (Cooperative MARL) over 300 episodes, displaying episodic packet throughput and collision rate alongside the 15-episode moving average `MA(15)`.*

1. **Episodic Variance vs. Moving Average `MA(15)`:** Each training episode spans $1{,}000$ virtual slots. Because backoff timers are drawn uniformly at random and 10 agents explore simultaneously, single-episode curves exhibit natural stochastic fluctuations; structural convergence is captured by the 15-episode moving average `MA(15)`.
2. **Training-vs-Evaluation Exploration Gap:** In V4 (`learning_curves_v4.png`), `MA(15)` enters its $2\%$ asymptotic convergence band at episode **$t^* = 15$**. During training, residual exploration remains active ($\epsilon_{\min} = 0.05$ across $N=10$ stations implies a $1 - 0.95^{10} \approx 40.1\%$ probability that at least one station takes a random action in any given slot). When greedy evaluation sets $\epsilon = 0$, collisions drop to **$6.86\% \pm 0.11\%$** across 30 seeds ($6.81\%$ at `seed=42`).

### 4.3 Why V4 Is the Chosen Solution

Across all evaluated candidates at $N=10$ ($n = 30$ seeds), **V4** is selected as the reference architecture because it achieves the **lowest collision rate of all protocols ($6.86\% \pm 0.11\%$, cutting collisions by $-67.8\%$ relative to BEB)**, **highest Jain's Fairness ($0.9995 \pm 0.0001$)**, and **normalized throughput $S = 0.5099 \pm 0.0007$** ($94.6\%$ of Bianchi's theoretical ceiling $S^* = 0.5391$), while also beating BEB in mean delay ($392.2 \pm 0.5$ vs. $397.4 \pm 0.6$ slots) and upper-tail latency ($\text{P95} = 804.0$ vs. $1213.0$). Furthermore, unlike stateless D-UCB1 (which collapses at $N \ge 20$ and under regime shifts) and unlike single-state V1, V4 generalizes zero-shot across dense networks ($N=20..50$) and wins non-stationary regime shifts ($N: 5 \to 25 \to 10$) with zero signaling overhead.

---

## 5. Experimental Results & Multi-Objective Evaluation

### 5.1 Multi-Seed Statistical Benchmark ($N = 10$, $n = 30$ Seeds: Mean $\pm$ 95% CI)

| Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Mean Delay [slots] ($\text{CI}_{95}$) | Median Delay [slots] | P95 Delay (pooled) [slots] | Jain's Fairness ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.5017 \pm 0.0006$ | $21.31\% \pm 0.10\%$ | $397.4 \pm 0.6$ | **$157.0$** | $1213.0$ | $0.9890 \pm 0.0016$ |
| **MAB (Discounted UCB1)** | $0.5119 \pm 0.0009$ | $18.30\% \pm 0.19\%$ | $390.7 \pm 0.7$ | $229.0$ | $1306.0$ | $0.9969 \pm 0.0005$ |
| **V1 (Conservative RL)** | **$0.5140 \pm 0.0007$** | $7.32\% \pm 0.13\%$ | **$389.1 \pm 0.5$** | $385.0$ | **$746.0$** | **$0.9995 \pm 0.0001$** |
| **V2 (Aggressive RL)** | $0.4407 \pm 0.0005$ | $33.45\% \pm 0.08\%$ | $453.9 \pm 0.6$ | $247.0$ | $1308.0$ | $0.9976 \pm 0.0004$ |
| **V3 (RL + History)** | $0.4782 \pm 0.0007$ | $26.02\% \pm 0.11\%$ | $418.2 \pm 0.6$ | $347.0$ | $1069.0$ | **$0.9995 \pm 0.0001$** |
| **DQN V4 (Cooperative MARL)** | $0.5099 \pm 0.0007$ | **$6.86\% \pm 0.11\%$** | $392.2 \pm 0.5$ | $376.0$ | $804.0$ | **$0.9995 \pm 0.0001$** |
| *Bianchi Analytical BEB (Theory, $m=6$)* | *0.5084* | *22.47%* | *---* | *---* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal ($S^*$)* | *0.5391* | *11.64% ($p^*=21.45\%$)* | *---* | *---* | *---* | *1.0000* |

*Note on Skewed Delay Shapes:* BEB's memoryless reset to $CW=16$ produces a bimodal, heavy-tailed delay profile ($\text{P05} = 30.0$, $\text{Median} = 157.0$, $\text{P95} = 1213.0$, $\text{CoV} = 3.49$), whereas V4 eliminates channel capture and compresses upper-tail latency ($\text{P05} = 44.0$, $\text{Median} = 376.0$, $\text{P95} = 804.0$, $\text{CoV} = 0.63$).

![Head-to-Head Protocol Benchmark](../results/head_to_head_beb_vs_v4.png)
*Figure 2: Direct statistical comparison ($n=30$ seeds, Mean $\pm$ 95% CI) between Standard IEEE 802.11 BEB ($m=6$) and Cooperative MARL V4 at $N=10$, demonstrating higher channel efficiency $S$, $-67.8\%$ lower collision rate, and lower mean MAC access delay with non-overlapping 95% CIs.*

![Packet Access Delay CDF](../results/delay_cdf_comparison.png)
*Figure 3: Empirical Cumulative Distribution Function (CDF) of per-packet MAC access delays pooled across $n = 30$ independent runs ($N=10$), highlighting V4's tighter upper tail ($\text{P95} = 804.0$ vs. $1213.0$ slots for BEB).*

### 5.2 Time-Normalized Physical Delivery Rate Comparison ($N = 10$, 30-Seed Mean vs. Seed = 42)

| Protocol / Model Variant | 30-Seed Mean $S$ | 30-Seed Delivery Rate [$\text{pkt}/1{,}000\,\sigma$] | 30-Seed Collision Rate | Seed 42 Delivery Rate [$\text{pkt}/1{,}000\,\sigma$] | Seed 42 Collision Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.5017 \pm 0.0006$ | $25.08$ | $21.31\% \pm 0.10\%$ | $25.01$ | $21.63\%$ |
| **DQN V1 (Conservative RL)** | **$0.5140 \pm 0.0007$** | **$25.70$** | $7.32\% \pm 0.13\%$ | **$25.80$** | $7.04\%$ |
| **DQN V2 (Aggressive RL)** | $0.4407 \pm 0.0005$ | $22.04$ | $33.45\% \pm 0.08\%$ | $22.14$ | $33.12\%$ |
| **Bandit (Discounted UCB1)** | $0.5119 \pm 0.0009$ | $25.59$ | $18.30\% \pm 0.19\%$ | $25.65$ | $18.15\%$ |
| **DQN V3 (RL + History)** | $0.4782 \pm 0.0007$ | $23.91$ | $26.02\% \pm 0.11\%$ | $24.11$ | $25.41\%$ |
| **DQN V4 (Cooperative MARL)** | $0.5099 \pm 0.0007$ | $25.50$ | **$6.86\% \pm 0.11\%$** | $25.56$ | **$6.81\%$** |

### 5.3 Multi-Seed Stateless Multi-Armed Bandit Ablation ($N = 10$, $n = 30$ Seeds)

*Evaluated across $n = 30$ independent random seeds (`42..71`) over $50{,}000$ virtual slots using MAC-layer `ACK` / `ACK Timeout` feedback (`scripts/compare_bandits.py`, `results/bandit_comparison.json`).*

| Protocol / Bandit Strategy | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (BEB Standard, $m=6$)** | $0.5017 \pm 0.0006$ | $21.31\% \pm 0.10\%$ | **$157.0$** / $1213.0$ | $0.9890 \pm 0.0016$ | Deterministic doubling ($16..1024$) |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4461 \pm 0.0112$ | $32.30\% \pm 2.09\%$ | $297.0$ / $1375.0$ | $0.8131 \pm 0.0320$ | $67.3\% / 24.8\% / 6.9\% / 1.0\%$ |
| **MAB: Epsilon-Greedy ($\epsilon=0.10$)** | $0.4733 \pm 0.0025$ | $27.19\% \pm 0.51\%$ | $254.0$ / $1429.0$ | $0.9834 \pm 0.0030$ | $61.9\% / 24.8\% / 9.1\% / 4.2\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4505 \pm 0.0116$ | $31.49\% \pm 2.17\%$ | $283.0$ / $1363.0$ | $0.8070 \pm 0.0326$ | $67.7\% / 23.2\% / 7.6\% / 1.5\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | **$0.5119 \pm 0.0009$** | $18.30\% \pm 0.19\%$ | $229.0$ / $1306.0$ | $0.9969 \pm 0.0005$ | $37.6\% / 28.6\% / 20.7\% / 13.0\%$ |
| **DQN V4 (Context-Aware Cooperative)** | $0.5099 \pm 0.0007$ | **$6.86\% \pm 0.11\%$** | $376.0$ / **$804.0$** | **$0.9995 \pm 0.0001$** | Context-conditioned on $H_5$ |

![Stateless Multi-Armed Bandit Comparison](../results/bandit_comparison.png)
*Figure 4: Left — Empirical Contention Window selection distribution across MAB strategies at $N=10$ ($n=30$ seeds). Right — Normalized Throughput $S(N)$ scaling from $N=5$ to $N=50$ (Mean $\pm$ 95% CI), illustrating the breakdown of stateless MABs versus context-aware DQN V4.*

### 5.4 Pareto Optimality & Fairness Analysis

![Pareto Frontier Analysis](../results/pareto_front_v4.png)
*Figure 5: Time-normalized multi-objective Pareto Frontier comparing Physical Delivery Rate ($\text{Packets}/1{,}000\,\sigma = 50\cdot S$) against Collision Rate (%) relative to Bianchi's analytical BEB collision bound ($22.47\%$) and theoretical capacity ceiling $S^*$ ($26.95\text{ pkt}/1{,}000\,\sigma$) at $N=10$ ($n=30$ seeds $\pm 95\%$ CI).*

Because event-driven steps have variable physical duration ($\sigma=1$, $T_s=30\sigma$, $T_c=26\sigma$), raw packet counts over a fixed `49,000`-step budget reflect unequal physical simulation horizons (`~477,000 σ` for BEB vs. `~229,000 σ` for V4 across the 30-seed benchmark). Normalizing by physical time via **Physical Delivery Rate** ($\text{pkt}/1{,}000\,\sigma = 50\cdot S$) removes this step-budget artifact: across the 30-seed benchmark, **V4** defines the ultra-low-collision boundary of the empirical Pareto frontier ($25.50\text{ pkt}/1{,}000\,\sigma$, $6.86\%$ collisions; $25.56\text{ pkt}/1{,}000\,\sigma$ and $6.81\%$ at `seed=42`), while **V1** defines the peak-throughput boundary ($25.70\text{ pkt}/1{,}000\,\sigma$, $7.32\%$ collisions; $25.80\text{ pkt}/1{,}000\,\sigma$ and $7.04\%$ at `seed=42`). Together, V4 and V1 form the non-dominated empirical frontier and strictly dominate **BEB** ($25.08\text{ pkt}/1{,}000\,\sigma$, $21.31\%$ collisions), **Bandit (D-UCB1)** ($25.59\text{ pkt}/1{,}000\,\sigma$, $18.30\%$), **V3** ($23.91\text{ pkt}/1{,}000\,\sigma$, $26.02\%$), and **V2** ($22.04\text{ pkt}/1{,}000\,\sigma$, $33.45\%$), cutting collisions by over $3\times$ relative to BEB while achieving near-perfect equity ($J = 0.9995$).

---

## 6. Scalability & Zero-Shot Generalization Stress-Testing ($N \in [5, 50]$, $n = 30$ Seeds)

*Evaluated in steady state over $50{,}000$ virtual slots across **$n = 30$ independent seeds (`42..71`)** per density (`scripts/scalability.py`, `results/scalability_results.json`) by transferring the V4 policy trained exclusively on $N=10$ to unseen network densities without retraining.*

| $N$ | Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Jain's Fairness |
| :---: | :--- | :---: | :---: | :---: |
| **5** | Bianchi BEB (Theory, $m=6$) | 0.5394 | 15.18% | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | **$0.5289 \pm 0.0005$** | $14.79\%$ | 0.9971 |
| | Bandit (Adaptive UCB1) | $0.5264 \pm 0.0007$ | $7.40\%$ | 0.9986 |
| | **V4 Zero-Shot (Trained $N=10$)** | $0.4506 \pm 0.0008$ | **$3.17\% \pm 0.09\%$** | **0.9996** |
| **10** | Bianchi BEB (Theory, $m=6$) | 0.5084 | 22.47% | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | $0.5017 \pm 0.0006$ | $21.31\%$ | 0.9890 |
| | Bandit (Adaptive UCB1) | **$0.5119 \pm 0.0009$** | $18.30\%$ | 0.9969 |
| | **V4 Zero-Shot (Trained $N=10$)** | $0.5099 \pm 0.0007$ | **$6.86\% \pm 0.11\%$** | **0.9995** |
| **20** | Bianchi BEB (Theory, $m=6$) | 0.4736 | 29.36% | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | $0.4706 \pm 0.0006$ | $27.95\%$ | 0.9769 |
| | Bandit (Adaptive UCB1) | $0.3966 \pm 0.0012$ | $41.00\%$ | 0.9947 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.5189 \pm 0.0006$** | **$14.12\% \pm 0.11\%$** | **0.9989** |
| **30** | Bianchi BEB (Theory, $m=6$) | 0.4517 | 33.37% | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | $0.4503 \pm 0.0005$ | $31.80\%$ | 0.9676 |
| | Bandit (Adaptive UCB1) | $0.2905 \pm 0.0008$ | $58.20\%$ | 0.9937 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.4984 \pm 0.0006$** | **$20.77\% \pm 0.10\%$** | **0.9984** |
| **50** | Bianchi BEB (Theory, $m=6$) | 0.4219 | 38.58% | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | $0.4221 \pm 0.0005$ | $36.49\%$ | 0.9510 |
| | Bandit (Adaptive UCB1) | $0.1733 \pm 0.0005$ | $75.40\%$ | 0.9902 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.4381 \pm 0.0005$** | **$33.22\% \pm 0.08\%$** | **0.9971** |

![Scalability and Generalization Analysis](../results/scalability_analysis.png)
*Figure 6: 3-panel scalability stress-test across station counts $N \in [5, 50]$ over $50{,}000$ virtual slots ($n = 30$ seeds, Mean $\pm$ 95% CI).*

**Principled Regime Comparison & Architectural Boundaries:**

1. **Zero-Shot Dominance in Dense Networks ($N \in \{20, 30, 50\}$):** Because the 5-slot occupancy history $H_5$ directly reflects medium contention density, V4 Zero-Shot generalizes remarkably well to congested topologies, outperforming both BEB and D-UCB1 across all medium-to-ultra-dense regimes: it increases normalized throughput by **$+10.3\%$** at $N=20$ ($0.5189$ vs. $0.4706$), **$+10.7\%$** at $N=30$ ($0.4984$ vs. $0.4503$), and **$+3.8\%$** at $N=50$ ($0.4381$ vs. $0.4221$), compresses 95th-percentile tail delay even at $N=50$ ($\text{P95} = 6008.4$ vs. BEB's $10496.8$ slots), and preserves near-perfect equity ($\ge 0.9971$ vs. BEB's $0.9510$ at $N=50$).
2. **Two Principled Architectural Boundaries:** (i) At light load ($N=5$), weights trained solely at $N=10$ over-defer ($S = 0.4506$ vs. BEB's $0.5289$, despite suppressing collisions to $3.17\% \pm 0.09\%$); and (ii) at extreme load ($N=50$), V4's discrete action cap $CW_{\max}=128$ ($m=3$) lies below Bianchi's theoretical optimum ($CW^* \approx 389$, or $\approx 360$ under the closed-form approximation), keeping collisions at $33.22\% \pm 0.08\%$ even though V4 still beats BEB's $36.49\%$. Notably, training V4 across a multi-density curriculum ($N \in [5, 40]$, purple curve in Figures 6 and 8) yields distinct neural weights that converge to the **exact same deterministic greedy policy** $\pi(s) = \arg\max_a Q(s, a)$ across all $224$ discrete states $[H_5, c_{\text{coll}}]$ under the $CW_{\max}=128$ cap, producing identical evaluation curves.

---

## 7. RL-Specific Protocol Evaluation & Sensitivity Analysis

To evaluate practical protocol deployability (`scripts/rl_metrics.py`, `results/rl_specific_metrics.json`):

* **Communication, Memory & Inference Overhead:** DQN V4 requires **$0\text{ bytes}$** of inter-station control signaling, **$4{,}868$ trainable parameters ($19.02\text{ KB}$)** in FP32, and **$66.1\,\mu\text{s}$** per-station CPU inference latency in Python (sub-microsecond on dedicated NIC hardware, well within IEEE 802.11 SIFS/DIFS timing budgets).
* **Convergence Horizon & Exploration Cost (`results/rl_training_vs_eval.png`):** V4 enters its $2\%$ asymptotic convergence band at episode **$t^* = 15$**, making the $300$-episode training horizon $20\times$ longer than initial convergence. Across $10$ independent training runs post-convergence (`episodes 15..300`), active $\varepsilon$-greedy training exhibits exploratory collision overhead from residual $\varepsilon_{\min} = 0.05$ probes, whereas frozen greedy evaluation ($\varepsilon = 0$) eliminates steady-state exploratory collisions ($6.86\% \pm 0.11\%$ across 30 seeds).
* **Hyperparameter Sensitivity Sweep ($\text{lr}$ and $\gamma$):** Sweeps across $\text{lr} \in \{10^{-4}, 5\times 10^{-4}, 10^{-3}\}$ and $\gamma \in \{0.85, 0.95, 0.99\}$ converge to the same stationary greedy policy ($S = 0.5092 \pm 0.0029$, $7.14\% \pm 0.63\%$ collisions), while the default configuration (`lr=5e-4, gamma=0.95`) avoids both aggressive Bellman target oscillations and excessive conservative drift.

![RL Training vs Evaluation](../results/rl_training_vs_eval.png)
*Figure 7: Convergence episode $t^* = 15$ and post-convergence training exploration trajectory ($\varepsilon$-greedy) versus frozen policy evaluation ($\varepsilon = 0$).*

---

## 8. Protocol Validation (30 Seeds, 95% CI)

To rigorously answer *when reinforcement learning is genuinely justified over tuned static rules* and to verify mathematical mechanics from first principles (`scripts/experiments.py`, `results/benchmarks_30seeds.json`, `tests/test_tiny_case_hand.py`), four additional 30-seed experiments (`seeds 42..71`, $30{,}000$ virtual slots per run, i.e., $29{,}000$ steady-state slots after the $1{,}000$-slot warm-up) and a hand-worked 2-node analytical trace were conducted.

### 8.1 Stationary Fairly Tuned Rule (`CW=64`) & Structural Ablations vs. Non-Stationary Regime Shift ($N: 5 \to 25 \to 10$)

For a fixed, known network size of $N=10$, Bianchi's optimal transmission probability $\tau^* = 0.0265$ corresponds to an ideal static window $CW^* = \frac{2}{\tau^*} - 1 \approx 74.5$, making **`CW=64`** the fairly tuned static baseline (no learning, fixed window). We compare it against BEB, `BEB Capped` ($m=3$, matching the learners' $CW_{\max}=128$ ceiling), exact `Tabular Q-Learning` ($224 \times 4$ table over $[H_5, c_{\text{coll}}]$), D-UCB1, DQN V4, and Bianchi's theoretical ceiling $S^*$ both in stationary $N=10$ and under an abrupt **non-stationary traffic surge** ($N: 5 \to 25 \to 10$, $n = 30$ seeds):

| Protocol / Policy | Stationary $N=10$ Throughput $S$ ($\text{CI}_{95}$) | Stationary $N=10$ Collision % ($\text{CI}_{95}$) | Non-Stationary ($5 \to 25 \to 10$) $S$ ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: |
| **Oracle: Bianchi Analytical Limit ($S^*$)** | `0.5391` | `11.64%` | — |
| **Static Tuned Rule (`CW=64`)** | **`0.5236 ± 0.0012`** | `13.43% ± 0.20%` | `0.4830 ± 0.0008` |
| **Tabular Q-Learning ($224 \times 4$)** | `0.5220 ± 0.0009` | `9.39% ± 0.16%` | — |
| **Standard IEEE 802.11 BEB ($m=6$)** | `0.5018 ± 0.0008` | `21.29% ± 0.13%` | `0.4931 ± 0.0006` |
| **BEB Capped ($m=3$, $CW \le 128$)** | `0.4888 ± 0.0007` | `24.05% ± 0.10%` | — |
| **Stateless Bandit (Discounted UCB1)** | `0.5134 ± 0.0010` | `18.04% ± 0.22%` | `0.4343 ± 0.0013` |
| **DQN V4 (Context-Aware Cooperative MARL)** | `0.5099 ± 0.0007` | **`6.87% ± 0.12%`** | **`0.4985 ± 0.0008`** |

*(Note: V4's stationary $S = 0.5099 \pm 0.0007$ over $30{,}000$ slots and $S = 0.5099 \pm 0.0007$ over $50{,}000$ slots in Table 5.1 are identical.)*

*(Note on Non-Stationary Adaptation: V4 uses the exact same checkpoint trained at $N=10$ via zero-shot transfer without online retraining; adaptation across $N: 5 \to 25 \to 10$ emerges dynamically from the $H_5$-conditioned policy, overlapping with the multi-density variant which induces the same deterministic greedy policy.)*

* **Stationary vs. Non-Stationary Trade-Off:** Capping BEB to $CW_{\max}=128$ ($m=3$) degrades performance ($S = 0.4888 \pm 0.0007$, $24.05\% \pm 0.10\%$ collisions), confirming that V4's gains stem from learned cooperative deferral rather than the window cap. When $N=10$ is static and known in advance, `Static Tuned Rule (CW=64)` ($S = 0.5236 \pm 0.0012$) and exact `Tabular Q-Learning` ($S = 0.5220 \pm 0.0009$, free of neural approximation error on the 224-state space) approach Bianchi's ceiling in raw throughput, whereas `DQN V4` prioritizes collision suppression ($6.87\% \pm 0.12\%$ vs. $13.43\% \pm 0.20\%$) at $S = 0.5099 \pm 0.0007$. If the network density is known and fixed and raw throughput is the sole objective, a well-tuned static heuristic suffices. Under abrupt density shifts ($N: 5 \to 25 \to 10$), however, context-aware **DQN V4 takes 1st place overall ($S = 0.4985 \pm 0.0008$, disjoint 95% CI)**, outperforming reactive `Standard BEB (m=6)` ($0.4931 \pm 0.0006$), `Static Tuned Rule (CW=64)` ($0.4830 \pm 0.0008$), and the stateless D-UCB1 bandit ($0.4343 \pm 0.0013$).

![Non-Stationary Traffic Adaptation](../results/non_stationary_adaptation.png)
*Figure 8: Windowed normalized throughput $S$ under abrupt non-stationary density shifts ($N: 5 \to 25 \to 10$, $n = 30$ seeds, Mean $\pm$ 95% CI), showing DQN V4 achieving the highest overall throughput ($S = 0.4985$) across regime transitions.*

### 8.2 Discount Factor ($\gamma$) Ablation & Convergence Diagnostics (30 Seeds)

* **Myopic ($\gamma = 0.0$) vs. Far-Sighted ($\gamma = 0.95$) on Decision Epochs (30 Seeds):** When trained at active MAC decision epochs, myopic updates ($\gamma = 0.0$, acting as a **Contextual Bandit** conditioned on $H_5$) and far-sighted updates ($\gamma = 0.95$) converge to the **exact same induced greedy policy** ($S = 0.5093 \pm 0.0000$, $6.99\% \pm 0.00\%$ collisions, median delay $376.2$ slots) because V4's $+2.0$ cooperative deferral bonus embeds immediate single-step social credit directly into $R_t$.
* **Exploration Cost & Behavioral vs. Numerical Convergence (30 Seeds):** Evaluating V4 across 30 evaluation seeds under $\varepsilon$-decreasing ($\varepsilon \to 0$) yields $S = 0.5099 \pm 0.0007$ ($6.87\% \pm 0.12\%$ collisions), while fixed residual exploration $\varepsilon \in \{0.05, 0.10, 0.20\}$ monotonically increases collisions ($7.03\%$, $7.29\%$, and $7.64\%$) while slightly raising throughput ($0.5115$, $0.5125$, and $0.5157$) due to occasional aggressive $CW=16$ probes; annealing $\varepsilon \to 0$ eliminates steady-state exploratory collisions. Simultaneously, tracking training trajectories highlights the distinction between **numerical convergence** and **behavioral convergence**: in concurrent IDQN, Bellman MSE loss fluctuates due to non-stationary multi-agent targets, whereas behavioral policy stability converges rapidly to **`100.0%` by Episode 50** (remaining at `100.0%` through Episodes 150 and 300).


![Exploration Cost and Convergence](../results/epsilon_and_convergence_analysis.png)
*Figure 9: Left — Steady-state throughput $S$ and collision rate across 30 seeds under $\varepsilon$-decreasing versus fixed $\varepsilon \in \{0.05, 0.10, 0.20\}$ relative to Bianchi's oracle $S^*$. Right — Behavioral policy stability versus numerical Bellman MSE loss across training episodes.*

---

## 9. Key Academic Insights & Conclusions

1. **Mathematical Grounding & Simulator Fidelity:** Empirical baseline results at $N=10$ ($n = 30$ seeds: $S = 0.5017 \pm 0.0006$, $21.31\% \pm 0.10\%$ collisions) closely track Bianchi's analytical DCF model ($m=6$, $S = 0.5084$, $22.47\%$ collisions) and theoretical optimum $S^* = 0.5391$, complemented by a hand-worked 2-node analytical trace (`tests/test_tiny_case_hand.py`, `32/32` automated unit tests passing).
2. **RL Value Depends on Non-Stationarity and Scale:** When $N=10$ is stationary and known a priori, `Static Tuned Rule (CW=64)` ($S = 0.5236 \pm 0.0012$) or exact `Tabular Q-Learning` ($S = 0.5220 \pm 0.0009$) maximizes raw throughput, whereas `DQN V4` halves collisions ($6.87\% \pm 0.12\%$). Under non-stationary traffic surges ($N: 5 \to 25 \to 10$), context-aware **DQN V4 takes 1st place overall ($S = 0.4985 \pm 0.0008$)**, and across dense topologies ($N=20, 30, 50$) V4 consistently outperforms both BEB and stateless D-UCB1.
3. **Cooperative Social-Welfare Shaping & Action-Space Design:** Rewarding passive deferral ($+2.0$) when another station succeeds resolves the distributed tragedy of the commons without inter-station messaging. At $N=10$, **V4** improves throughput ($+1.65\%$), cuts collision rate by **$-67.8\%$** relative, compresses tail latency ($\text{P95} = 804.0$ vs. $1213.0$), and achieves near-perfect fairness ($0.9995$) with zero signaling overhead, while extending coverage cleanly to both light loads ($N=5$) and ultra-dense networks ($N=50$) motivates expanding the discrete action space up to $CW_{\max}=1024$ ($m=6$) paired with a multi-density curriculum ($N \sim \mathcal{U}[5, 50]$).

---

## 10. Reproducibility Instructions, Critical Limitations & Future Work

### 10.1 Reproducibility Commands

```bash
python main.py                  # Interactive research console
python main.py --all            # Full 13-step sequential pipeline
python main.py --head-to-head   # 30-seed 95% CI benchmark across all models, BEB vs. V4 plot & Delay CDF
python main.py --bandits        # 30-seed 95% CI comparison of all 4 Multi-Armed Bandit strategies
python main.py --scalability    # 30-seed Zero-Shot scalability stress-test across N=[5, 10, 20, 30, 50]
python main.py --rl-metrics     # RL-specific protocol evaluation (t*, exploration cost, overhead, sensitivity)
python main.py --experiments    # 30-seed benchmarks (gamma/epsilon ablations, non-stationary shift, CW=64 & S*)
python main.py --evaluate       # Single-seed comparative benchmark table with Bianchi bounds
python main.py --test           # Run all 32 automated unit tests (incl. hand-worked 2-node MDP)
```

### 10.2 Critical Discussion, Modeling Assumptions & Future Extensions
- **Non-Stationarity in Independent Multi-Agent Training:** Simultaneous Q-network updates across $N = 10$ stations introduce numerical Bellman target drift during training, yet behavioral policy stability converges to `100.0%` by Episode 50, and at active decision epochs over 30 seeds both $\gamma = 0.0$ and $\gamma = 0.95$ induce the exact same greedy policy ($S = 0.5093 \pm 0.0000$, $6.99\% \pm 0.00\%$ collisions).
- **Single-Density Conservatism ($N=5$) & Action-Space Cap ($CW_{\max}=128$):** Single-density training at $N=10$ induces conservatism at light load ($N=5$, $S = 0.4506$ vs. BEB's $0.5289$), while capping DQN actions at $\{16, 32, 64, 128\}$ ($m=3$) lies below Bianchi's theoretical optimum ($CW^* \approx 389$) at $N=50$. Expanding the action head to 7 actions ($CW \in \{16 \dots 1024\}$) paired with a multi-density curriculum $N \sim \mathcal{U}[5, 50]$ is the direct path to universal dominance across all load regimes.
- **Deliberate Simulator Abstractions:** (i) The environment models a single collision domain (no hidden or exposed terminals) with saturated/infinite-backlog queues; (ii) DIFS, SIFS, and payload are aggregated into $T_s$ and $T_c$, with discrete backoff sampled uniformly in $\{0, 1, \dots, CW - 1\}$ and a $1{,}000$-slot transient warm-up discarded on runs $\ge 5{,}000$ slots — this discrete slot-level granularity (where waiting stations observe one full idle slot $\sigma = 1.0$ after a busy event before decrementing backoff, whereas Bianchi models post-DIFS transitions continuously at the slot boundary) accounts for the small empirical offset (within `~2%`) from Bianchi's prediction across all evaluated protocols; (iii) stations observe recent channel occupancy $H_5$ and consecutive collisions without observing their internal residual backoff counter $b_t$, framing per-slot control as a decentralized POMDP; and (iv) training uses a vanilla DQN (`lr=5e-4`, no gradient clipping).
- **Future Extensions:** Natural extensions include non-saturated/bursty traffic arrivals, multi-hop topologies with hidden terminals, expanded $CW \in [16, 1024]$ action spaces with multi-density curricula, and CTDE actor-critic architectures (e.g., MAPPO) with bounded inter-station control signaling.
