# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

---

## Abstract

This project investigates autonomous medium-access optimization for IEEE 802.11 **CSMA/CA** by replacing the rigid **Binary Exponential Backoff (BEB)** rule for Contention Window ($CW$) selection with decentralized learning agents. Three paradigms are evaluated by combining **Analytical Modeling** (Bianchi's 2000 Markov chain solver and theoretical capacity ceiling $S^*$) and **Discrete Slotted Simulation** on a unified 802.11 MAC/PHY simulator: standard IEEE 802.11 BEB ($CW_{\min}=16, CW_{\max}=1024, m=6$), four stateless Multi-Armed Bandits (MAB), and four iterations of parameter-shared Deep Q-Networks (V1–V4).

Evaluated in steady state across **$n = 30$ independent seeds** (`42..71`, $50{,}000$ total virtual slots per run (discarding the first $1{,}000$ slots as transient warm-up to leave $49{,}000$ steady-state slots)) with **$95\%$ confidence intervals**, the cooperative MARL variant **V4** achieves normalized throughput $S = 0.5230 \pm 0.0007$ and collision rate $13.50\% \pm 0.12\%$ at $N=10$ (outperforming empirical BEB $0.5013 \pm 0.0005$ and $21.42\% \pm 0.08\%$ collisions with non-overlapping 95% CIs across all primary metrics), reducing mean packet MAC access delay to $382.1 \pm 0.5$ slots (vs. $397.1 \pm 0.7$ slots; P95 $= 889.0$ vs. $1202.0$) and reaching Jain's Fairness $= 0.9995 \pm 0.0001$ (vs. $0.9891 \pm 0.0021$) with **$0\text{ bytes}$** of signaling overhead, **$19.02\text{ KB}$** memory footprint, and **$55.35\,\mu\text{s}$** per-station CPU inference latency. Across zero-shot density scaling ($N \in [5, 10, 20, 30, 50]$, 30 seeds), V4 trained at $N=10$ achieves the highest $S$ at $N=10$ ($0.5230$) and $N=20$ ($0.4716$), while revealing a principled architectural boundary at $N=30$ ($0.4022$) and $N=50$ ($0.2454$) against full-range BEB ($CW_{\max}=1024$) due to V4's discrete action cap at $CW_{\max}=128$ ($m=3$). Complementary **$n = 30$ seed experiments** (`seeds 42..71`) further benchmark all paradigms against a **fairly tuned static rule (`CW=64`)** and **Bianchi's analytical ceiling ($S^* = 0.5391$)**, showing that while static tuning excels when $N=10$ is stationary and known a priori ($S = 0.5232 \pm 0.0009$), under abrupt non-stationary traffic surges ($N: 5 \to 25 \to 10$) reactive **BEB ($m=6$)** retains the highest aggregate throughput ($0.4925 \pm 0.0007$) via wide exponential backoff ($CW_{\max}=1024$), whereas context-aware **V4** ($0.4807 \pm 0.0009$) significantly outperforms stateless D-UCB1 ($0.4639 \pm 0.0011$).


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
* **Completeness & Skew-Aware Statistics:** Because packet access delays are strongly right-skewed (Coefficient of Variation $\text{CoV} = \sigma / \mu > 1$), we report **Mean $\pm \text{CI}_{95}$**, **Median (P50)**, **5th/95th Percentiles (P05/P95)**, and the full **Empirical CDF**, alongside collision rate, Jain's fairness index, and **RL-specific protocol metrics** (convergence episode $t^*$, exploration cost, behavioral vs. numerical convergence, memory/latency footprint, control overhead, and hyperparameter sensitivity).
* **Note on Energy Metrics:** Energy consumption and network lifetime are deliberately out of scope: the simulator abstracts the radio PHY layer, and the project's focus is on MAC contention efficiency (throughput, collisions, delay, fairness) under saturated traffic. RL control overhead is instead measured in memory footprint (19.02 KB), inference latency (55.35 µs), and signaling bytes (0).
* **Transient Removal & Statistical Significance:** Whenever a run spans at least $5{,}000$ virtual slots (`max_steps >= 5000`), `CSMAEnv` automatically discards the first **$1{,}000$ slots** as a warm-up transient (`warmup_steps = 1000`), resetting packet counters, elapsed airtime, and delay arrays before recording steady-state metrics over the remaining $49{,}000$ slots (or $29{,}000$ slots in the $30{,}000$-slot `--experiments` suite). All multi-seed benchmarks, non-stationary shifts, and $\gamma$/$\varepsilon$ ablations execute across **$n = 30$ independent seeds** (`42..71`). Mean values are reported with Student-$t$ **95% confidence intervals** ($t_{0.975, 29} = 2.045$) and verified via the **95% CI Non-Overlap Test**.

Through comparative evaluation on unified IEEE 802.11 physical airtime models ($T_s = 30$, $T_c = 26$, $T_{\text{payload}} = 20$, $\sigma = 1$) and mathematical validation against **Bianchi's (2000) analytical 2D Markov chain model**, we demonstrate:

1. **IEEE 802.11 DCF Standard BEB ($CW_{\min}=16, CW_{\max}=1024, m=6$):** Delivers a 30-seed steady-state empirical collision rate of **$21.42\% \pm 0.08\%$** and normalized throughput $S = 0.5013 \pm 0.0005$ at $N=10$, closely tracking Bianchi's analytical collision prediction ($22.47\%$) and $S = 0.5084$.
2. **Stateless Multi-Armed Bandits (Greedy, $\epsilon$-Greedy, Optimistic Init, D-UCB1):** Operating strictly on local MAC-layer `ACK` vs. `ACK Timeout` outcomes without channel history across $n = 30$ seeds, **Discounted UCB1** achieves $S = 0.5184 \pm 0.0008$ ($16.42\% \pm 0.16\%$ collisions) at fixed $N=10$ by learning a balanced $CW$ mix, whereas *Pure Greedy* suffers severe channel capture (Fairness $= 0.7584 \pm 0.0308$) and *Optimistic Initial Values* over-selects aggressive windows ($30.53\% \pm 1.67\%$ collisions). However, stateless D-UCB1 degrades sharply at high station densities (**$63.59\%$ collisions and $S = 0.2553$ at $N=50$**) and under abrupt traffic surges ($S = 0.4639$ under $N: 5 \to 25 \to 10$) due to the lack of temporal carrier sensing.
3. **V1 through V3 Deep RL Exploration:** Illustrates the behavioral progression across iterative state and reward designs on 30 seeds at $N=10$: conservative collision suppression in V1 ($6.76\% \pm 0.12\%$ collisions, $S = 0.5106 \pm 0.0007$), aggressive contention in V2 ($6.96\% \pm 0.13\%$ collisions, $S = 0.5100 \pm 0.0008$), and history-augmented contention without cooperative rewards in V3 ($16.02\% \pm 0.10\%$ collisions, $S = 0.5187 \pm 0.0006$).
4. **V4 Cooperative MARL with Physical Carrier Sensing:** At $N=10$ (30 seeds), V4 achieves **$S = 0.5230 \pm 0.0007$** ($+4.3\%$ over empirical BEB), reduces collisions by **$-37.0\%$** relative ($13.50\% \pm 0.12\%$), lowers mean packet access delay to **$382.1 \pm 0.5$ slots** ($-3.8\%$; P95 $= 889.0$ vs. $1202.0$), and achieves **Jain's Fairness Index = $0.9995 \pm 0.0001$** (vs. $0.9891 \pm 0.0021$) with **$0\text{ bytes}$** of signaling overhead, **$19.02\text{ KB}$** model size, and **$55.35\,\mu\text{s}$** per-station CPU inference latency.
5. **Scalability, Zero-Shot Generalization & Non-Stationary Regime Adaptation:** Across $n = 30$ seeds per density, V4 trained strictly on $N=10$ achieves the highest $S$ at $N=10$ ($0.5230$) and $N=20$ ($0.4716$), while showing lower $S$ than BEB at $N=30$ ($0.4022$ vs. $0.4483$) and $N=50$ ($0.2454$ vs. $0.4199$) due to its action cap at $CW_{\max}=128$ ($m=3$). Under dynamic regime shifts ($N: 5 \to 25 \to 10$, 30 seeds), context-aware V4 ($S = 0.4807 \pm 0.0009$) outperforms stateless D-UCB1 ($S = 0.4639 \pm 0.0011$).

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
For $N=10$ stations, numerical optimization gives $\tau^* = 0.0265$ (corresponding to an ideal static window $CW^* = \frac{2}{\tau^*} - 1 \approx 74.5$) and the theoretical ceiling **$S^* = 0.5391$**, with an event collision rate of **$11.64\%$** (and conditional station collision probability $p^* = 1 - (1 - \tau^*)^{N-1} = 21.46\%$)—lower than BEB's operating point ($22.47\%$ event collision rate), though non-zero: the theoretical ceiling is achieved by moderating collisions while keeping the channel busy with useful payloads, rather than eliminating collisions via excessive idleness.

---

## 3. Learning Agent Architectures & 7-Step MDP Formulation

### 3.1 Seven-Step RL Protocol Design Formulation

Following the structured RL protocol design methodology, the autonomous CSMA/CA control problem is formalized as a decentralized Markov Decision Process (CTDE training, decentralized execution):

| Design Step | Formal Specification in `CSMAEnv` / `DQNAgent` |
| :--- | :--- |
| **1. Control Knob** | Station-level Contention Window $CW_i \in \{16, 32, 64, 128\}$ sampled upon packet completion/collision ($b \sim \mathcal{U}\{0, \dots, CW_i-1\}$), leaving IEEE 802.11 carrier-sense freezing intact. |
| **2. Agent** | Parameter-shared Independent Deep Q-Network (`DQNAgent`, $4{,}868$ parameters, $19.02\text{ KB}$) deployed locally at each station with $0\text{ bytes}$ inter-node signaling. |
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

For stateful, context-aware reinforcement learning, all $N$ stations share a single policy network $\theta$ (`6 -> 64 -> 64 -> 4` MLP, **$4{,}868$ trainable parameters**, **$19.02\text{ KB}$** in FP32), executing decentralized inferences based on local observations:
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

Standard BEB ($m=6$, up to $CW_{\max}=1024$) achieves $S = 0.5013 \pm 0.0005$ with a collision rate of $21.42\% \pm 0.08\%$ across 30 seeds at $N=10$. Because $CW$ resets to 16 immediately upon a single success, contending stations repeatedly re-enter high-contention states, creating chronic packet collisions and higher short-term variance across nodes (Fairness $= 0.9891 \pm 0.0021$).

#### 2. Stateless Multi-Armed Bandits: Exploration vs. Non-Stationarity

Without observing the channel history vector $H_5$, bandit strategies exhibit distinct multi-agent dynamics across $n = 30$ seeds:

- **Pure Greedy** locks onto the first successful arm ($CW=16$, selected $63.8\%$ of the time), causing asymmetric *channel capture* (Jain's Fairness drops to $0.7584 \pm 0.0308$, $S = 0.4620 \pm 0.0091$, $29.40\% \pm 1.73\%$ collisions).
- **Optimistic Initial Values** drives stations toward small contention windows ($64.8\%$ on $CW=16$, $25.9\%$ on $CW=32$), inflating collisions to $30.53\% \pm 1.67\%$ ($S = 0.4560 \pm 0.0089$, Fairness $= 0.7889 \pm 0.0254$).
- **Constant $\epsilon$-Greedy** prevents permanent lock-in via $10\%$ random exploration ($46.5\% / 28.7\% / 16.2\% / 8.5\%$), restoring fairness ($0.9713 \pm 0.0049$) and reaching $S = 0.5000 \pm 0.0016$ ($21.39\% \pm 0.38\%$ collisions).
- **Discounted UCB1** spreads selections smoothly across all windows ($32.6\% / 28.2\% / 22.4\% / 16.8\%$), approximating Bianchi's optimal mean window for $N=10$ ($S = 0.5184 \pm 0.0008$, $16.42\% \pm 0.16\%$ collisions, Fairness $= 0.9964 \pm 0.0006$). However, because it lacks real-time carrier sense history, it cannot defer effectively when $N$ increases.

#### 3. V1 & V2: Conservative vs. Aggressive Contention Profiles

In V1, collision penalties $(-1.0)$ suppress collisions to $6.76\% \pm 0.12\%$ ($S = 0.5106 \pm 0.0007$, Fairness $= 0.9994 \pm 0.0001$), operating conservatively via wider backoffs ($25.47\text{ pkt}/1{,}000\,\sigma$, $5{,}863$ packets over $49{,}000$ event steps at seed=42) with a median access delay of $376.0$ slots. V2 explores aggressive reward weighting, achieving $S = 0.5100 \pm 0.0008$ and $6.96\% \pm 0.13\%$ collisions across 30 seeds ($25.70\text{ pkt}/1{,}000\,\sigma$, $5{,}970$ packets and $6.40\%$ collisions at seed=42), remaining below V4's channel efficiency ($26.25\text{ pkt}/1{,}000\,\sigma$).

#### 4. V3 (History Window): Uncoordinated Channel Awareness

V3 expands the observation space to the 6D channel-history state without V4's cooperative social-welfare shaping, reaching $S = 0.5187 \pm 0.0006$ and $16.02\% \pm 0.10\%$ collisions across 30 seeds ($10{,}213$ packets and $15.98\%$ collisions at `seed=42`, P95 delay $= 973.4$ slots).

#### 5. V4 (Cooperative MARL): Breaking the Pareto Barrier & Reward Shaping Rationale

V4 combines realistic carrier sense countdown freezing with a **social-welfare congestion-aware reward** modulated by the empirical busy-channel fraction $f_{\text{busy}} = \frac{1}{5}\sum_{k=1}^{5} H_{5,k} \in [0, 1]$:
$$r_t^i = \begin{cases} +5.0 + 2.0\,f_{\text{busy}}, & \text{if node } i \text{ transmits successfully} \\ +2.0, & \text{if node } i \text{ deferred while another node transmitted successfully} \\ -2.0 - 2.5\,f_{\text{busy}}, & \text{if node } i \text{ collided} \\ 0.0, & \text{if node } i \text{ deferred during collision} \\ -0.05, & \text{if channel is completely idle} \end{cases}$$

**Game-Theoretic Justification of V4 Reward Coefficients:**

- **Strict Preference Ordering ($+5.0 + 2.0 f_{\text{busy}} > +2.0 > 0.0 > -0.05 > -2.0 - 2.5 f_{\text{busy}}$):** Transmitting alone remains strictly preferable to deferring ($+5.0 > +2.0$), preventing the underutilization of V1. However, deferring during another station's successful transmission yields a substantial positive payoff ($+2.0$), transforming channel access from a zero-sum Prisoner's Dilemma into a cooperative coordination game.
- **Congestion-Scaled Deterrence ($f_{\text{busy}}$):** Scaling collision penalties up to $-4.5$ when the channel history is heavily occupied discourages aggressive $CW=16$ selections during bursts of contention, while rewarding clean capture of congested slots ($+7.0$).
- **Anti-Stagnation Shaping ($-0.05$ on idle slots):** A mild negative penalty when the medium is completely idle discourages all stations from simultaneously selecting $CW=128$, ensuring high channel utilization without triggering excessive contention.

### 4.2 Training Convergence & Learning Curve Analysis (V1–V4)

![V4 Cooperative MARL Training Dynamics](../results/learning_curves_v4.png)
*Figure 1: Training convergence of Method 4 (Cooperative MARL) over 300 episodes, displaying episodic packet throughput and collision rate alongside the 15-episode moving average `MA(15)`.*

1. **Episodic Variance vs. Moving Average `MA(15)`:** Each training episode spans $1{,}000$ virtual slots. Because backoff timers are drawn uniformly at random and 10 agents explore simultaneously, single-episode curves exhibit natural stochastic fluctuations; structural convergence is captured by the 15-episode moving average `MA(15)`.
2. **Training-vs-Evaluation Exploration Gap:** In V4 (`learning_curves_v4.png`), `MA(15)` enters its $2\%$ asymptotic convergence band at episode **$t^* = 15$**. During training, residual exploration remains active ($\epsilon_{\min} = 0.05$ across $N=10$ stations implies a $1 - 0.95^{10} \approx 40.1\%$ probability that at least one station takes a random action in any given slot). When greedy evaluation sets $\epsilon = 0$, collisions drop to **$13.50\% \pm 0.12\%$** across 30 seeds ($13.08\%$ at `seed=42`).

### 4.3 Why V4 Is the Chosen Solution

Across all evaluated candidates at $N=10$ ($n = 30$ seeds), **V4** is selected as the reference architecture because it achieves the **highest normalized throughput ($S = 0.5230 \pm 0.0007$)**, **lowest mean packet access delay ($382.1 \pm 0.5$ slots)**, and **highest Jain's Fairness ($0.9995 \pm 0.0001$)** while reducing collisions by **$-37.0\%$** relative to BEB ($13.50\%$ vs. $21.42\%$). Unlike V1 and V2 (which achieve lower collision rates via overly conservative backoff pacing, yielding $25.47\text{--}25.70\text{ pkt}/1{,}000\,\sigma$ vs. V4's $26.25\text{ pkt}/1{,}000\,\sigma$ at `seed=42`), and unlike stateless D-UCB1 (which degrades at $N=50$ and under non-stationary shifts), V4 maintains high utilization, fairness, and context-aware adaptability with zero signaling overhead.

---

## 5. Experimental Results & Multi-Objective Evaluation

### 5.1 Multi-Seed Statistical Benchmark ($N = 10$, $n = 30$ Seeds: Mean $\pm$ 95% CI)

| Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Mean Delay [slots] ($\text{CI}_{95}$) | Median Delay [slots] | P95 Delay (pooled) [slots] | Jain's Fairness ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard, $m=6$)** | $0.5013 \pm 0.0005$ | $21.42\% \pm 0.08\%$ | $397.1 \pm 0.7$ | **$190.0$** | $1202.0$ | $0.9891 \pm 0.0021$ |
| **DQN V4 (Cooperative MARL)** | **$0.5230 \pm 0.0007$** | **$13.50\% \pm 0.12\%$** | **$382.1 \pm 0.5$** | $354.0$ | **$889.0$** | **$0.9995 \pm 0.0001$** |

*Note on Skewed Delay Shapes:* BEB's memoryless reset to $CW=16$ produces a bimodal, heavy-tailed delay profile ($\text{P05} = 31.0$, $\text{Median} = 190.0$, $\text{P95} = 1202.0$, $\text{CoV} = 2.74$), whereas V4 eliminates channel capture and compresses upper-tail latency ($\text{P05} = 35.0$, $\text{Median} = 354.0$, $\text{P95} = 889.0$, $\text{CoV} = 0.69$).

![Head-to-Head Protocol Benchmark](../results/head_to_head_beb_vs_v4.png)
*Figure 2: Direct statistical comparison ($n=30$ seeds, Mean $\pm$ 95% CI) between Standard IEEE 802.11 BEB ($m=6$) and Cooperative MARL V4 at $N=10$, demonstrating higher channel efficiency $S$, lower collision rate, and lower mean MAC access delay with non-overlapping 95% CIs.*

![Packet Access Delay CDF](../results/delay_cdf_comparison.png)
*Figure 3: Empirical Cumulative Distribution Function (CDF) of per-packet MAC access delays pooled across $n = 30$ independent runs ($N=10$), highlighting V4's tighter upper tail ($\text{P95} = 889.0$ vs. $1202.0$ slots for BEB).*

### 5.2 Deterministic Single-Seed Benchmark ($N = 10$, Seed = 42, 50,000 Slots)

| Protocol / Model Variant | Normalized Throughput $S$ | Collision Rate | Delivered Packets | Median Delay [slots] | P95 Delay [slots] | Jain's Fairness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $0.5001$ | $21.82\%$ | $12{,}199$ | **$194.0$** | $1229.0$ | $0.9906$ |
| **DQN V1** | $0.5095$ | $7.05\%$ | $5{,}863$ | $376.0$ | $804.0$ | $0.9995$ |
| **DQN V2** | $0.5139$ | **$6.40\%$** | $5{,}970$ | $370.0$ | **$796.0$** | **$0.9997$** |
| **Bandit (Discounted UCB1)** | $0.5188$ | $16.17\%$ | $10{,}358$ | $225.0$ | $1282.1$ | $0.9932$ |
| **DQN V3** | $0.5188$ | $15.98\%$ | $10{,}213$ | $326.0$ | $973.4$ | $0.9989$ |
| **DQN V4 (Cooperative MARL)** | **$0.5250$** | $13.08\%$ | $9{,}194$ | $347.0$ | $885.4$ | $0.9995$ |

### 5.3 Multi-Seed Stateless Multi-Armed Bandit Ablation ($N = 10$, $n = 30$ Seeds)

*Evaluated across $n = 30$ independent random seeds (`42..71`) over $50{,}000$ virtual slots using MAC-layer `ACK` / `ACK Timeout` feedback (`scripts/compare_bandits.py`, `results/bandit_comparison.json`).*

| Protocol / Bandit Strategy | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (BEB Standard, $m=6$)** | $0.5013 \pm 0.0005$ | $21.42\% \pm 0.08\%$ | **$190.0$** / $1202.0$ | $0.9891 \pm 0.0021$ | Deterministic doubling ($16..1024$) |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4620 \pm 0.0091$ | $29.40\% \pm 1.73\%$ | $272.0$ / $1374.0$ | $0.7584 \pm 0.0308$ | $63.8\% / 25.7\% / 8.1\% / 2.4\%$ |
| **MAB: Epsilon-Greedy ($\epsilon=0.10$)** | $0.5000 \pm 0.0016$ | $21.39\% \pm 0.38\%$ | $227.0$ / $1379.0$ | $0.9713 \pm 0.0049$ | $46.5\% / 28.7\% / 16.2\% / 8.5\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4560 \pm 0.0089$ | $30.53\% \pm 1.67\%$ | $277.0$ / $1361.0$ | $0.7889 \pm 0.0254$ | $64.8\% / 25.9\% / 7.7\% / 1.6\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | $0.5184 \pm 0.0008$ | $16.42\% \pm 0.16\%$ | $223.0$ / $1306.0$ | $0.9964 \pm 0.0006$ | $32.6\% / 28.2\% / 22.4\% / 16.8\%$ |
| **DQN V4 (Context-Aware Cooperative)** | **$0.5230 \pm 0.0007$** | **$13.50\% \pm 0.12\%$** | $354.0$ / **$889.0$** | **$0.9995 \pm 0.0001$** | Context-conditioned on $H_5$ |

![Stateless Multi-Armed Bandit Comparison](../results/bandit_comparison.png)
*Figure 4: Left — Empirical Contention Window selection distribution across MAB strategies at $N=10$ ($n=30$ seeds). Right — Normalized Throughput $S(N)$ scaling from $N=5$ to $N=50$ (Mean $\pm$ 95% CI), illustrating the breakdown of stateless MABs versus context-aware DQN V4.*

### 5.4 Pareto Optimality & Fairness Analysis

![Pareto Frontier Analysis](../results/pareto_front_v4.png)
*Figure 5: Time-normalized multi-objective Pareto Frontier comparing Physical Delivery Rate ($\text{Packets}/1{,}000\,\sigma = 50\cdot S$) against Collision Rate (%) relative to Bianchi's analytical BEB collision bound ($22.47\%$) and theoretical capacity ceiling $S^*$ ($26.95\text{ pkt}/1{,}000\,\sigma$) at $N=10$ (`seed=42`).*

Because event-driven steps have variable physical duration ($\sigma=1$, $T_s=30\sigma$, $T_c=26\sigma$), raw packet counts over a fixed `49,000`-step budget reflect unequal physical simulation horizons (`~487,900 σ` for BEB vs. `~350,200 σ` for V4). Normalizing by physical time via **Physical Delivery Rate** ($\text{pkt}/1{,}000\,\sigma = 50\cdot S$) removes this step-budget artifact: **V4** achieves the highest delivery rate ($26.25\text{ pkt}/1{,}000\,\sigma$, $13.08\%$ collisions, $S = 0.5250$), strictly dominating **BEB** ($25.00\text{ pkt}/1{,}000\,\sigma$, $21.82\%$ collisions), **Bandit (UCB1)** ($25.94\text{ pkt}/1{,}000\,\sigma$, $16.17\%$), and **V3** ($25.94\text{ pkt}/1{,}000\,\sigma$, $15.98\%$), while **V2** ($25.70\text{ pkt}/1{,}000\,\sigma$, $6.40\%$) defines the ultra-low-collision boundary of the empirical Pareto frontier. **V4 is the balanced Pareto-optimal operating point** for channel efficiency and equity ($J = 0.9995$).

---

## 6. Scalability & Zero-Shot Generalization Stress-Testing ($N \in [5, 50]$, $n = 30$ Seeds)

*Evaluated in steady state over $50{,}000$ virtual slots across **$n = 30$ independent seeds (`42..71`)** per density (`scripts/scalability.py`, `results/scalability_results.json`) by transferring the V4 policy trained exclusively on $N=10$ to unseen network densities without retraining. `Median Delay [slots]` reports the mean of per-seed median packet delays across the 30 runs.*

| $N$ | Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Median Delay [slots] | Jain's Fairness |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **5** | Bianchi BEB (Theory, $m=6$) | 0.5394 | 15.18% | --- | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | **$0.5295 \pm 0.0007$** | $14.79\% \pm 0.12\%$ | 128.6 | 0.9971 |
| | Bandit (Adaptive UCB1) | $0.5234 \pm 0.0008$ | $6.75\% \pm 0.14\%$ | 119.3 | 0.9986 |
| | **V4 Zero-Shot (Trained $N=10$)** | $0.5149 \pm 0.0007$ | **$6.15\% \pm 0.11\%$** | 185.0 | **0.9997** |
| **10** | Bianchi BEB (Theory, $m=6$) | 0.5084 | 22.47% | --- | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | $0.5013 \pm 0.0005$ | $21.42\% \pm 0.08\%$ | 189.6 | 0.9891 |
| | Bandit (Adaptive UCB1) | $0.5184 \pm 0.0008$ | $16.42\% \pm 0.16\%$ | 222.7 | 0.9964 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.5230 \pm 0.0007$** | **$13.50\% \pm 0.12\%$** | 353.4 | **0.9995** |
| **20** | Bianchi BEB (Theory, $m=6$) | 0.4736 | 29.36% | --- | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | $0.4690 \pm 0.0007$ | $27.95\% \pm 0.12\%$ | 283.1 | 0.9769 |
| | Bandit (Adaptive UCB1) | $0.4381 \pm 0.0011$ | $33.62\% \pm 0.18\%$ | 484.2 | 0.9947 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.4716 \pm 0.0008$** | **$26.93\% \pm 0.14\%$** | 712.6 | **0.9991** |
| **30** | Bianchi BEB (Theory, $m=6$) | 0.4517 | 33.37% | --- | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | **$0.4483 \pm 0.0005$** | **$31.80\% \pm 0.08\%$** | 364.8 | 0.9676 |
| | Bandit (Adaptive UCB1) | $0.3611 \pm 0.0010$ | $46.87\% \pm 0.15\%$ | 843.9 | 0.9937 |
| | **V4 Zero-Shot (Trained $N=10$)** | $0.4022 \pm 0.0009$ | $39.76\% \pm 0.14\%$ | 1147.0 | **0.9985** |
| **50** | Bianchi BEB (Theory, $m=6$) | 0.4219 | 38.58% | --- | 1.0000 |
| | Baseline (BEB Standard, $m=6$) | **$0.4199 \pm 0.0006$** | **$36.87\% \pm 0.10\%$** | 515.7 | 0.9511 |
| | Bandit (Adaptive UCB1) | $0.2553 \pm 0.0007$ | $63.59\% \pm 0.10\%$ | 1948.5 | 0.9902 |
| | **V4 Zero-Shot (Trained $N=10$)** | $0.2454 \pm 0.0010$ | $65.03\% \pm 0.15\%$ | 3501.2 | **0.9969** |

![Scalability and Generalization Analysis](../results/scalability_analysis.png)
*Figure 6: 3-panel scalability stress-test across station counts $N \in [5, 50]$ over $50{,}000$ virtual slots ($n = 30$ seeds, Mean $\pm$ 95% CI).*

**Principled Regime Comparison & Action-Space Analysis:**

1. **Moderate-to-Dense Contention ($N \in \{10, 20\}$):** V4 Zero-Shot outperforms empirical BEB and D-UCB1 at both $N=10$ ($S = 0.5230$ vs. $0.5013$) and $N=20$ ($S = 0.4716$ vs. $0.4690$), with lower collision rates ($13.50\%$ and $26.93\%$). At $N=5$, V4 suppresses collisions to $6.15\% \pm 0.11\%$ (vs. $14.79\%$) with $S = 0.5149 \pm 0.0007$.
2. **Action-Space Ceiling Against Full-Range BEB ($N \ge 30$):** In extreme-density networks ($N \in \{30, 50\}$), standard IEEE 802.11 BEB ($m=6$) achieves higher aggregate throughput than V4 Zero-Shot ($0.4483$ vs. $0.4022$ at $N=30$; $0.4199$ vs. $0.2454$ at $N=50$). This behavior has a clear physical cause: standard BEB expands $CW$ up to **$1024$** ($m=6$ stages), whereas DQN V4 was trained at $N=10$ with a discrete 4-action head capped at **$CW_{\max} = 128$** ($m=3$). Under $N=50$ saturated stations, Bianchi's optimal attempt probability is $\tau^* \approx 0.0056$ (corresponding to $CW \approx 350 > 128$), which lies outside V4's discrete action range. At the same time, BEB's deep exponential doubling ($CW \in \{256, 512, 1024\}$) induces short-term channel capture by lucky stations, degrading BEB's Jain's Fairness from $0.9971$ ($N=5$) down to **$0.9511$ ($N=50$)**, whereas V4 preserves near-perfect equity (**$0.9969$**) across all 50 nodes.

---

## 7. RL-Specific Protocol Evaluation & Sensitivity Analysis

To evaluate practical protocol deployability (`scripts/rl_metrics.py`, `results/rl_specific_metrics.json`):

* **Communication, Memory & Inference Overhead:** DQN V4 requires **$0\text{ bytes}$** of inter-station control signaling, **$4{,}868$ trainable parameters ($19.02\text{ KB}$)** in FP32, and **$55.35\,\mu\text{s}$** per-station CPU inference latency in Python (sub-microsecond on dedicated NIC hardware, well within IEEE 802.11 SIFS/DIFS timing budgets).
* **Convergence Horizon & Exploration Cost (`results/rl_training_vs_eval.png`):** V4 enters its $2\%$ asymptotic convergence band at episode **$t^* = 15$**, making the $300$-episode training horizon $20\times$ longer than initial convergence. Across $10$ independent training runs post-convergence (`episodes 15..300`), active $\varepsilon$-greedy training achieves $S = 0.5173 \pm 0.0006$ ($13.13\% \pm 0.14\%$ collisions) compared to $S = 0.5166 \pm 0.0076$ ($13.30\% \pm 3.51\%$ collisions) under frozen greedy evaluation ($\varepsilon = 0$) on fresh seeds, yielding an exploration throughput differential $\Delta S = -0.0007$ (statistically indistinguishable within overlapping 95% CIs).
* **Exploratory Hyperparameter Sensitivity ($n = 3$ Training Seeds per Configuration):**
  * `Baseline Config (lr=5e-4, gamma=0.95)`: $S = 0.5156 \pm 0.0080$, Coll = $8.10\% \pm 3.65\%$ (lowest throughput CI half-width and lowest collision variance across training seeds).
  * `High LR (lr=1e-3, gamma=0.95)`: $S = 0.5236 \pm 0.0181$, Coll = $13.96\% \pm 5.62\%$.
  * `Long Horizon (lr=5e-4, gamma=0.99)`: $S = 0.5198 \pm 0.0185$, Coll = $11.55\% \pm 9.01\%$.
  * `Low LR (lr=1e-4, gamma=0.95)`: $S = 0.5104 \pm 0.0094$, Coll = $10.84\% \pm 19.05\%$.
  * `Myopic Horizon (lr=5e-4, gamma=0.85)`: $S = 0.5070 \pm 0.0255$, Coll = $12.56\% \pm 20.79\%$.

![RL Training vs Evaluation](../results/rl_training_vs_eval.png)
*Figure 7: Convergence episode $t^* = 15$ and post-convergence training exploration trajectory ($\varepsilon$-greedy, mean of 10 runs) versus frozen policy evaluation ($\varepsilon = 0$).*

---

## 8. Protocol Validation (30 Seeds, 95% CI)

To rigorously answer *when reinforcement learning is genuinely justified over tuned static rules* and to verify mathematical mechanics from first principles (`scripts/experiments.py`, `results/benchmarks_30seeds.json`, `tests/test_tiny_case_hand.py`), four additional 30-seed experiments (`seeds 42..71`, $30{,}000$ virtual slots per run, i.e., $29{,}000$ steady-state slots after the $1{,}000$-slot warm-up) and a hand-worked 2-node analytical trace were conducted.

### 8.1 Stationary Fairly Tuned Rule (`CW=64`) vs. Non-Stationary Regime Shift ($N: 5 \to 25 \to 10$)

For a fixed, known network size of $N=10$, Bianchi's optimal transmission probability $\tau^* = 0.0265$ corresponds to an ideal static window $CW^* = \frac{2}{\tau^*} - 1 \approx 74.5$, making **`CW=64`** the fairly tuned static baseline (no learning, fixed window). We compare it against BEB, D-UCB1, DQN V4, and Bianchi's theoretical ceiling $S^*$ both in stationary $N=10$ and under an abrupt **non-stationary traffic surge** ($N: 5 \to 25 \to 10$, $n = 30$ seeds):

| Protocol / Policy | Stationary $N=10$ Throughput $S$ ($\text{CI}_{95}$) | Stationary $N=10$ Collision % ($\text{CI}_{95}$) | Non-Stationary ($5 \to 25 \to 10$) $S$ ($\text{CI}_{95}$) |
| :--- | :---: | :---: | :---: |
| **Oracle: Bianchi Analytical Limit ($S^*$)** | `0.5391` | `11.64%` | — |
| **Static Tuned Rule (`CW=64`)** | **`0.5232 ± 0.0009`** | **`13.48% ± 0.15%`** | `0.4823 ± 0.0008` |
| **Standard IEEE 802.11 BEB ($m=6$)** | `0.5012 ± 0.0007` | `21.44% ± 0.12%` | **`0.4925 ± 0.0007`** |
| **Stateless Bandit (Discounted UCB1)** | `0.5185 ± 0.0010` | `16.38% ± 0.22%` | `0.4639 ± 0.0011` |
| **DQN V4 (Context-Aware Cooperative MARL)** | `0.5227 ± 0.0009` | `13.56% ± 0.16%` | `0.4807 ± 0.0009` |

*(Note: V4's stationary $S = 0.5227 \pm 0.0009$ over $30{,}000$ slots and $S = 0.5230 \pm 0.0007$ over $50{,}000$ slots in Table 5.1 have overlapping 95% confidence intervals.)*

*(Note on Non-Stationary Adaptation: V4 uses the exact same checkpoint trained at $N=10$ via zero-shot transfer without online retraining; adaptation across $N: 5 \to 25 \to 10$ emerges dynamically from the $H_5$-conditioned policy.)*

* **Stationary vs. Non-Stationary Trade-Off:** When $N=10$ is static and known in advance, `Static Tuned Rule (CW=64)` ($S = 0.5232 \pm 0.0009$) and `DQN V4` ($S = 0.5227 \pm 0.0009$) both approach Bianchi's theoretical ceiling $S^* = 0.5391$. Under abrupt density shifts ($N: 5 \to 25 \to 10$), context-aware **DQN V4** ($S = 0.4807 \pm 0.0009$) clearly outperforms the stateless D-UCB1 bandit ($S = 0.4639 \pm 0.0011$) by conditioning on local channel history $H_5$, while reactive `Standard BEB (m=6)` ($0.4925 \pm 0.0007$) and `Static Tuned Rule (CW=64)` ($0.4823 \pm 0.0008$) benefit from wider/fixed backoff resilience during the $N=25$ surge peak.

![Non-Stationary Traffic Adaptation](../results/non_stationary_adaptation.png)
*Figure 8: Windowed normalized throughput $S$ under abrupt non-stationary density shifts ($N: 5 \to 25 \to 10$, $n = 30$ seeds, Mean $\pm$ 95% CI), contrasting static `CW=64` and stateless D-UCB1 against context-aware DQN V4.*

### 8.2 Discount Factor ($\gamma$) Ablation & Convergence Diagnostics (30 Seeds)

* **Myopic ($\gamma = 0.0$) vs. Far-Sighted ($\gamma = 0.95$) on Decision Epochs (30 Seeds):** When trained at active MAC decision epochs, the myopic agent ($\gamma = 0.0$, acting as a **Contextual Bandit** conditioned on $H_5$) achieves $S = 0.5179 \pm 0.0024$ ($7.93\% \pm 0.43\%$ collisions) compared to $S = 0.5174 \pm 0.0053$ ($10.04\% \pm 3.20\%$ collisions) for $\gamma = 0.95$. Because their 95% confidence intervals overlap (`[0.5155, 0.5203]` vs. `[0.5121, 0.5227]`), the two settings are **not statistically distinct in mean throughput $S$**; rather, the motivation for $\gamma = 0.0$ lies in **learning stability**: in decentralized multi-agent Q-learning (IDQN), concurrent policy updates create moving Bellman targets $r + \gamma \max_{a'} Q(s', a')$, so setting $\gamma = 0.0$ halves the throughput CI half-width ($\pm 0.0024$ vs. $\pm 0.0053$) and cuts collision variability across seeds ($\pm 0.43\%$ vs. $\pm 3.20\%$) while retaining temporal channel awareness via $H_5$.
* **Exploration Regularization & Behavioral vs. Numerical Convergence (30 Seeds):** Evaluating V4 across 30 evaluation seeds under $\varepsilon$-decreasing ($\varepsilon \to 0$) yields $S = 0.5227 \pm 0.0009$ ($13.56\% \pm 0.16\%$ collisions), while fixed residual exploration $\varepsilon \in \{0.05, 0.10, 0.20\}$ yields $S = 0.5228 \pm 0.0008$, $0.5234 \pm 0.0008$, and $0.5238 \pm 0.0009$. All configurations remain within overlapping 95% confidence intervals (with $\varepsilon$-decreasing indistinguishable from $\varepsilon = 0.05$ and $\varepsilon = 0.10$), demonstrating that small residual exploration does not degrade steady-state throughput here and instead acts as a mild anti-synchronization regularizer across symmetric stations. Simultaneously, tracking training trajectories highlights the distinction between **numerical convergence** and **behavioral convergence**: in concurrent IDQN, Bellman MSE loss drifts upward due to non-stationary multi-agent targets, whereas induced greedy policies progressively align with the final strategy (`29.69%` policy stability at episode 50 and `37.5%` at episode 150) and stabilize to **$100.0\%$** policy stability at the final episode.


![Exploration Cost and Convergence](../results/epsilon_and_convergence_analysis.png)
*Figure 9: Left — Steady-state throughput $S$ and collision rate across 30 seeds under $\varepsilon$-decreasing versus fixed $\varepsilon \in \{0.05, 0.10, 0.20\}$ relative to Bianchi's oracle $S^*$. Right — Behavioral policy stability versus numerical Bellman MSE loss across training episodes (averaged over 8 independent training runs).*

---

## 9. Key Academic Insights & Conclusions

1. **Mathematical Grounding & Simulator Fidelity:** Empirical baseline results at $N=10$ ($n = 30$ seeds: $S = 0.5013 \pm 0.0005$, $21.42\% \pm 0.08\%$ collisions) closely track Bianchi's analytical DCF model ($m=6$, $S = 0.5084$, $22.47\%$ collisions) and theoretical optimum $S^* = 0.5391$, complemented by a hand-worked 2-node analytical trace (`tests/test_tiny_case_hand.py`).
2. **Stationary Tuned Rules & Stateless Bandits vs. Context-Aware Deep RL:** When $N=10$ is stationary and known a priori, `Static Tuned Rule (CW=64)` achieves $S = 0.5232 \pm 0.0009$ alongside `DQN V4` ($S = 0.5227 \pm 0.0009$). Under dense deployments ($N=50$, $63.59\%$ collisions) or abrupt traffic surges ($N: 5 \to 25 \to 10$, $S = 0.4639$), stateless D-UCB1 degrades sharply, whereas context-aware **DQN V4** adapts via local channel history $H_5$ ($S = 0.4807 \pm 0.0009$).
3. **The Power of Cooperative Social-Welfare Shaping & Action-Space Design:** Rewarding passive deferral ($+2.0$) when another station succeeds resolves the distributed tragedy of the commons without inter-station messaging. At $N=10$, **V4** improves throughput ($+4.3\%$), collision rate ($-37.0\%$ relative), mean delay ($-3.8\%$), and fairness ($0.9995$) simultaneously over BEB with zero signaling overhead, while our 30-seed scalability stress-test establishes that extending Deep RL to extreme contention ($N \ge 30$) requires expanding the discrete action space up to $CW_{\max}=1024$ ($m=6$).

---

## 10. Reproducibility Instructions, Critical Limitations & Future Work

### 10.1 Reproducibility Commands

```bash
python main.py                  # Interactive research console
python main.py --all            # Full sequential pipeline
python main.py --head-to-head   # 30-seed 95% CI benchmark across all models, BEB vs. V4 plot & Delay CDF
python main.py --bandits        # 30-seed 95% CI comparison of all 4 Multi-Armed Bandit strategies
python main.py --scalability    # 30-seed Zero-Shot scalability stress-test across N=[5, 10, 20, 30, 50]
python main.py --rl-metrics     # RL-specific protocol evaluation (t*, exploration cost, overhead, sensitivity)
python main.py --experiments    # 30-seed benchmarks (gamma/epsilon ablations, non-stationary shift, CW=64 & S*)
python main.py --evaluate       # Single-seed comparative benchmark table with Bianchi bounds
python main.py --test           # Run automated unit test suite (incl. hand-worked 2-node MDP)
```

### 10.2 Critical Discussion, Modeling Assumptions & Future Extensions
- **Non-Stationarity in Independent Multi-Agent Training:** Simultaneous Q-network updates across $N = 10$ stations introduce numerical Bellman target drift and run-to-run training variance across seeds. In our exploratory sensitivity sweep ($n = 3$ training seeds, $t_{0.975,2}=4.303$), `Baseline Config (lr=5e-4, gamma=0.95)` achieves the tightest variance ($S = 0.5156 \pm 0.0080$, collision CI $\pm 3.65\%$), whereas `Low LR (lr=1e-4)` ($\pm 19.05\%$ collision CI) and `Myopic Horizon (gamma=0.85)` ($\pm 20.79\%$ collision CI) exhibit wide cross-seed spread when individual runs remain in overly conservative regimes; at active decision epochs over 30 seeds, myopic updates ($\gamma=0.0$, $S = 0.5179 \pm 0.0024$) effectively eliminate bootstrapping variance.
- **Discrete Action-Space Ceiling ($CW_{\max}=128$ vs. $1024$):** Limiting DQN actions to $\{16, 32, 64, 128\}$ ($m=3$) enables fast convergence at $N=10$ and $N=20$ ($S = 0.4716$ vs. $0.4690$ for BEB) but caps maximum backoff under $N \ge 30$ congestion relative to standard BEB ($m=6$). Expanding the action head to 7 actions ($CW \in \{16 \dots 1024\}$) or training across a curriculum of densities $N \sim \mathcal{U}[5, 50]$ is the direct path to universal high-density dominance.
- **Deliberate Simulator Abstractions:** (i) The environment models a single collision domain (no hidden or exposed terminals) with saturated/infinite-backlog queues; (ii) DIFS is absorbed into the aggregate frame durations $T_s, T_c$, with discrete backoff sampled uniformly in $\{0, 1, \dots, CW - 1\}$ and a $1{,}000$-slot transient warm-up discarded on runs $\ge 5{,}000$ slots — this discrete slot-level granularity (where waiting stations observe one full idle slot $\sigma = 1.0$ after a busy event before decrementing backoff, whereas Bianchi models post-DIFS transitions continuously at the slot boundary) accounts for the constant ~0.5%–1.4% empirical offset across all evaluated protocols; (iii) stations observe recent channel occupancy $H_5$ and consecutive collisions without observing their internal residual backoff counter $b_t$, framing per-slot control as a decentralized POMDP; and (iv) training uses a vanilla DQN (`lr=5e-4`, no gradient clipping).
- **Future Extensions:** Natural extensions include non-saturated/bursty traffic arrivals, multi-hop topologies with hidden terminals, expanded $CW \in [16, 1024]$ action spaces, and CTDE actor-critic architectures (e.g., MAPPO) with bounded inter-station control signaling.
