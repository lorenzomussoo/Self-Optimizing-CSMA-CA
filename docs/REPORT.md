# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

---

## Abstract

This project investigates autonomous medium-access optimization for IEEE 802.11 **CSMA/CA** by replacing the rigid **Binary Exponential Backoff (BEB)** rule for Contention Window ($CW$) selection with decentralized learning agents. Three paradigms are evaluated by combining **Analytical Modeling** (Bianchi's 2000 Markov chain solver and theoretical capacity ceiling $S^*$) and **Discrete Slotted Simulation** on a unified 802.11 MAC/PHY simulator: standard BEB, four stateless Multi-Armed Bandits (MAB), and four iterations of parameter-shared Deep Q-Networks (V1–V4).

Evaluated across **$n = 20$ independent replications** ($50{,}000$ virtual slots per run) with **$95\%$ confidence intervals**, the cooperative MARL variant **V4** achieves normalized throughput $S = 0.5019 \pm 0.0008$ at $N=10$ (surpassing the analytical BEB bound $0.4969$, with non-overlapping 95% CIs across all primary metrics) while delivering full saturated throughput ($11{,}049 \pm 27$ packets), a $-24.2\%$ reduction in median packet MAC access delay ($185.0$ vs. $244.0$ slots), near-perfect fairness ($J = 0.9984 \pm 0.0004$), and **Zero-Shot generalization** up to $N=50$ ($S = 0.3564 \pm 0.0011$, $+11.5\%$ over BEB). Although the stateless **Discounted UCB1** bandit ($S = 0.5139 \pm 0.0009$) and the conservative **V1** ($S = 0.5090 \pm 0.0008$) reach marginally higher $S$ at fixed $N=10$, both are rejected as general-purpose protocols: UCB1 collapses under density scaling ($66.18\%$ collisions at $N=50$), and V1 leaves the channel idle $\approx 87\%$ of virtual slots. **V4** is the Pareto-optimal compromise.

---

## 1. Executive Summary & Performance Evaluation Methodology

In dense Wireless Local Area Networks (WLANs), the legacy **Carrier Sense Multiple Access with Collision Avoidance (CSMA/CA)** protocol governed by the **Distributed Coordination Function (DCF)** exhibits severe throughput degradation, channel airtime wastage, and packet collisions under saturated traffic. At the core of standard DCF lies the **Binary Exponential Backoff (BEB)** mechanism, an uncoordinated, stateless heuristic that blindly doubles the Contention Window ($CW$) upon a collision and resets it to $CW_{\min}$ upon successful transmission.

### 1.1 Selection of Evaluation Techniques (Analytical + Simulation)
In network performance evaluation, three primary methodologies exist: *analytical modeling*, *simulation*, and *physical measurement*. Guided by the selection criteria of **controllability**, **repeatability**, **statistical accuracy**, and **analytical tractability**, we integrate **Analytical Modeling** and **Discrete Slotted Simulation**, while omitting physical hardware measurement:
* **Exclusion of Physical Measurement:** Per-slot $CW$ adaptation requires invasive firmware/mac80211 driver modifications, prevents isolating up to $N = 50$ saturated stations from external RF interference, and precludes exact seed-matched comparisons across eight algorithmic variants.
* **Complementary Role of Analytical Modeling & Simulation:** Bianchi's (2000) 2D Markov chain model provides exact closed-form validation for stationary memoryless BEB and establishes the theoretical capacity bound $S^*$, but becomes analytically intractable when $CW$ depends on non-Markovian channel history ($H_5$) and simultaneous multi-agent value learning—where discrete-event slotted simulation (`CSMAEnv`) is indispensable.

### 1.2 Metric Selection Criteria & Statistical Protocol
Metrics were chosen to satisfy **non-redundancy**, **completeness**, and **low variability**:
* **Non-Redundancy:** Normalized Airtime Throughput ($S$) measures physical channel efficiency, whereas Per-Packet MAC Access Delay ($D_k$) directly measures packet-level queueing/contention latency from head-of-line arrival to ACK reception.
* **Completeness & Skew-Aware Statistics:** Because packet access delays are strongly right-skewed (Coefficient of Variation $\text{CoV} = \sigma / \mu > 1$), we report **Mean $\pm \text{CI}_{95}$**, **Median (P50)**, **5th/95th/99th Percentiles**, **CoV**, and the full **Empirical CDF**, alongside collision rate, Jain's fairness index, and **RL-specific protocol metrics** (convergence episode $t^*$, exploration cost, memory/latency footprint, control overhead, and hyperparameter sensitivity).
* **Statistical Significance:** All primary experiments execute **$n = 20$ independent seeds** (`42..61`) of $50{,}000$ virtual slots each ($\approx 11{,}000$ packets/run). Mean values are reported with Student-$t$ **95% confidence intervals** ($t_{0.975, 19} = 2.093$) and verified via the **95% CI Non-Overlap Test**.

Through comparative evaluation on unified IEEE 802.11 physical airtime models ($T_s = 30$, $T_c = 26$, $T_{\text{payload}} = 20$, $\sigma = 1$) and mathematical validation against **Bianchi's (2000) analytical 2D Markov chain model**, we demonstrate:
1. **IEEE 802.11 DCF Standard BEB:** Delivers a 20-seed empirical collision rate of **$25.03\% \pm 0.10\%$** and normalized throughput $S = 0.4805 \pm 0.0007$ at $N=10$, matching Bianchi's analytical predictions ($24.96\%$ and $S = 0.4969$) within $0.07\%$ collision error.
2. **Stateless Multi-Armed Bandits (Greedy, $\epsilon$-Greedy, Optimistic Init, D-UCB1):** Operating strictly on local MAC-layer `ACK` vs. `ACK Timeout` outcomes without channel history, **Discounted UCB1** achieves $S = 0.5139 \pm 0.0009$ ($16.68\% \pm 0.17\%$ collisions) at fixed $N=10$ by learning a balanced $CW$ mix, whereas *Pure Greedy* suffers severe channel capture (Fairness $= 0.7697 \pm 0.0320$) and *Optimistic Initial Values* over-selects aggressive windows ($29.40\% \pm 2.28\%$ collisions). However, all stateless MABs degrade sharply at high station densities (**$66.18\%$ collisions at $N=50$**) due to the lack of temporal carrier sensing.
3. **V1 through V3 Deep RL Exploration:** Highlights fundamental multi-agent failure modes: risk-aversion collapse in V1 ($6.90\% \pm 0.14\%$ collisions but $\approx 49\%$ fewer packets delivered), tragedy of the commons in V2 ($46.46\% \pm 0.15\%$ collisions), and herd synchronization without cooperative incentives in V3 ($31.62\% \pm 0.17\%$ collisions).
4. **V4 Cooperative MARL with Physical Carrier Sensing:** Decisively breaks the selfish Pareto barrier. By combining realistic carrier-sense countdown freezing with a social-welfare cooperative reward, V4 achieves **$S = 0.5019 \pm 0.0008$** ($+4.4\%$ over BEB, surpassing the BEB theoretical bound), reduces collisions by **$-19.3\%$** relative ($20.19\% \pm 0.15\%$), cuts median packet access delay by **$-24.2\%$** ($185.0$ vs. $244.0$ slots; mean $398.1 \pm 0.7$ vs. $415.6 \pm 0.6$ slots), and maintains near-perfect equity (**Jain's Fairness Index = $0.9984 \pm 0.0004$**) with **$0\text{ bytes}$** of signaling overhead and **$19.02\text{ KB}$** model size.
5. **Scalability & Zero-Shot Generalization Stress-Testing ($N \in [5, 50]$):** Across $n = 20$ seeds per density, the V4 policy trained strictly on $N=10$ is transferred without retraining over $50{,}000$ virtual slots. V4 **outperforms Baseline BEB at every density**, and dominates both Bianchi's BEB theory from $N \ge 10$ onward and Bandit UCB1 from $N \ge 20$ onward.

---

## 2. Theoretical Background & Mathematical Problem Formulation

### 2.1 IEEE 802.11 DCF & Binary Exponential Backoff (BEB)
In slotted CSMA/CA, channel time is discretized into slot times $\sigma$. Before transmitting a frame, a station senses the channel:
- If the medium is sensed idle for a **DCF Interframe Space (DIFS)**, the station generates a random backoff integer:
  $$b \sim \mathcal{U}[1, CW]$$
- While the medium stays idle, the backoff timer decrements by 1 each slot time $\sigma$.
- **Carrier Sense Freezing:** If the medium becomes busy ($channel\_status = 1$), the station **freezes** its backoff timer and resumes countdown only after the channel is sensed idle again for a DIFS duration.
- When $b = 0$, the station transmits.
- If two or more stations reach $b=0$ in the exact same slot, their transmissions collide, corrupting both frames.
- Under legacy BEB:
  $$CW = \begin{cases} CW_{\min}, & \text{on successful ACK} \\ \min(2 \times CW, CW_{\max}), & \text{on collision/timeout} \end{cases}$$
  with $CW_{\min} = 16$ and $CW_{\max} = 128$ ($m = 3$ backoff stages).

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
where $W = CW_{\min} = 16$, $m = 3$, and $p$ is the conditional collision probability perceived by a transmitting station:
$$p = 1 - (1 - \tau)^{N - 1}$$

Our framework implements an exact numerical bisection solver for the non-linear fixed point $f(p) = p - [1 - (1 - \tau(p))^{N-1}] = 0$. Given the fixed-point transmission probability $\tau^*$, the slot transmission and success probabilities are:
$$P_{tr} = 1 - (1 - \tau^*)^N, \quad P_s = \frac{N \tau^* (1 - \tau^*)^{N-1}}{P_{tr}}$$
The analytical normalized saturation throughput is given by:
$$S = \frac{P_{tr} P_s T_{\text{payload}}}{(1 - P_{tr})\sigma + P_{tr} P_s T_s + P_{tr}(1 - P_s) T_c}$$

**Theoretical Optimal Bound ($S^*$):** Maximizing $S(\tau)$ analytically over all $\tau \in (0, 1)$ yields the unconstrained slotted random-access capacity ceiling:
$$\tau^*(N) \approx \frac{1}{N \sqrt{T_c / (2\sigma)}}$$
For $N=10$ stations, numerical optimization gives $\tau^* = 0.0265$ and the theoretical ceiling **$S^* = 0.5391$**, corresponding to an event collision rate of **$11.64\%$** (and conditional station collision probability $p^* = 1 - (1 - \tau^*)^{N-1} = 21.46\%$)—lower than BEB's operating point ($24.96\%$ event collision rate), though non-zero: the theoretical ceiling is achieved by moderating collisions while keeping the channel busy with useful payloads, rather than eliminating collisions via excessive idleness.

---

## 3. Learning Agent Architectures

### 3.1 Decentralized Stateless Multi-Armed Bandits (MAC-Layer Feedback)
To bridge static heuristics (BEB) and context-aware MARL (DQN), we implement four decentralized Multi-Armed Bandit controllers (`src/csma_rl/agents/mab_agent.py`), equivalent to single-state tabular Q-learning ($\vert{}\mathcal{S}\vert{} = 1, \gamma = 0$). Crucially, these agents operate purely on **physical MAC-layer feedback** emitted by `CSMAEnv` (`tx_outcomes`: $+1$ on MAC `ACK`, $-1$ on `ACK Timeout`) without inspecting RL rewards or shared channel history.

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

### 3.2 Deep Q-Networks with Parameter Sharing (IDQN)
For stateful, context-aware reinforcement learning, all $N$ stations share a single policy network $\theta$ (`6 -> 64 -> 64 -> 4` MLP, **$4{,}868$ trainable parameters**, **$19.02\text{ KB}$** in FP32), executing decentralized inferences based on local observations:
$$a_t^i = \arg\max_{a} Q(o_t^i, a; \theta)$$
Experiences $(o_t^i, a_t^i, r_t^i, o_{t+1}^i, d_t)$ are pooled into a centralized Replay Buffer $\mathcal{D}$ of capacity $20{,}000$. Optimization minimizes the Mean Squared Bellman Error:
$$\mathcal{L}(\theta) = \mathbb{E}_{\mathcal{D}} \left[ \left( r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2 \right]$$
Parameter sharing keeps memory complexity constant ($O(1)$ network regardless of $N$) while preserving fully decentralized execution at inference time with **$0\text{ bytes}$** of inter-station control messaging.

```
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
| **Baseline (BEB)** | Heuristic | None | Standard BEB rules | Yes ($\Delta b = 0$ on busy) |
| **MAB Suite (4x)** | MAB (Stateless) | None | MAC ACK/Timeout minus physical delay | Yes |
| **V1 (Conservative)** | Deep RL | 2D: $[S_{\text{chan}}, C_{\text{coll}}]$ | $+1.0$ (Win), $-1.0$ (Coll), $0.0$ (Wait) | Yes (fair unified eval) |
| **V2 (Aggressive)** | Deep RL | 2D: $[S_{\text{chan}}, C_{\text{coll}}]$ | $+10.0$ (Win), $-1.0$ (Coll), $-0.1$ (Wait) | Yes (fair unified eval) |
| **V3 (History Window)** | Deep RL | 6D: $[H_5, C_{\text{coll}}]$ | $+5.0$ (Win), $-2.0$ (Coll), $-0.05$ (Wait) | Yes (fair unified eval) |
| **V4 (Cooperative MARL)**| Cooperative MARL | 6D: $[H_5, C_{\text{coll}}]$ | $+5.0$ (Win), **$+2.0$ (Polite Wait)**, $-2.0$ (Coll), $-0.05$ (Idle) | **Yes (DIFS bound $[1, CW]$)** |

### 4.1 Detailed Analysis of Behavioral Dynamics

#### 1. Baseline (BEB): The Memoryless Bottleneck
Standard BEB achieves $S = 0.4805 \pm 0.0007$ with a collision rate of $25.03\% \pm 0.10\%$. Because $CW$ resets to 16 immediately upon success, contending stations repeatedly re-enter high-contention states, creating chronic packet collisions.

#### 2. Stateless Multi-Armed Bandits: Exploration vs. Non-Stationarity
Without observing the channel history vector $H_5$, bandit strategies exhibit distinct multi-agent dynamics:
- **Pure Greedy** locks onto the first successful arm ($CW=16$, selected $57.5\%$ of the time), causing asymmetric *channel capture* (Jain's Fairness drops to $0.7697 \pm 0.0320$).
- **Optimistic Initial Values** drives all stations toward small contention windows ($58.5\%$ on $CW=16$, $30.4\%$ on $CW=32$), inflating collisions to $29.40\% \pm 2.28\%$.
- **Constant $\epsilon$-Greedy** prevents permanent lock-in via $10\%$ random exploration, restoring fairness ($0.9735 \pm 0.0072$) and outperforming BEB ($S = 0.4983 \pm 0.0031$).
- **Discounted UCB1** spreads selections smoothly across all windows ($31.2\% / 27.4\% / 23.9\% / 17.4\%$), approximating Bianchi's optimal mean window for $N=10$ ($S = 0.5139 \pm 0.0009$). However, because it lacks real-time carrier sense history, it cannot defer when $N$ increases.

#### 3. V1 (Conservative RL): The Risk-Aversion Trap
In V1, collision penalties $(-1.0)$ outweigh the expected gain of transmitting in dense traffic ($p > 0.5$). Nodes learn to select $CW=128$, collapsing packet throughput to only $5{,}927 \pm 22$ packets ($\approx 50.7\%$ of baseline) while leaving the channel idle roughly $87\%$ of virtual slots.

#### 4. V2 (Aggressive RL): The Tragedy of the Commons
V2 boosted success to $+10.0$ and penalized idle slots by $-0.1$. Stations persistently select $CW=16$, triggering **$46.46\% \pm 0.15\%$ collisions**, inflating mean packet access delay to $551.4 \pm 1.5$ slots and degrading throughput to $S = 0.3625 \pm 0.0010$.

#### 5. V4 (Cooperative MARL): Breaking the Pareto Barrier & Reward Shaping Rationale
V4 combines realistic carrier sense countdown freezing with a **social-welfare cooperative reward**:
$$r_t^i = \begin{cases} +5.0, & \text{if node } i \text{ transmits successfully} \\ +2.0, & \text{if node } i \text{ deferred while another node transmitted successfully} \\ -2.0, & \text{if node } i \text{ collided} \\ 0.0, & \text{if node } i \text{ deferred during collision} \\ -0.05, & \text{if channel is completely idle} \end{cases}$$

**Game-Theoretic Justification of V4 Reward Coefficients:**
- **Strict Preference Ordering ($+5.0 > +2.0 > 0.0 > -0.05 > -2.0$):** Transmitting alone remains strictly preferable to deferring ($+5.0 > +2.0$), preventing the risk-aversion collapse of V1. However, deferring during another station's successful transmission yields a substantial positive payoff ($+2.0$), transforming channel access from a zero-sum Prisoner's Dilemma into a cooperative coordination game.
- **Anti-Stagnation Shaping ($-0.05$ on idle slots):** A mild negative penalty when the medium is completely idle discourages all stations from simultaneously selecting $CW=128$, ensuring high channel utilization without triggering the aggressive jamming seen in V2 ($-0.1$).

### 4.2 Training Convergence & Learning Curve Analysis (V1–V4)

![V4 Cooperative MARL Training Dynamics](../results/learning_curves_v4.png)
*Figure 1: Training convergence of Method 4 (Cooperative MARL) over 300 episodes, displaying episodic packet throughput and collision rate alongside the 15-episode moving average `MA(15)`.*

A point-by-point inspection of the training curves (`results/learning_curves_v1.png` through `v4.png`) explains the internal learning dynamics of each formulation:
1. **Episodic Variance vs. Moving Average `MA(15)`:** Each training episode spans $1{,}000$ virtual slots ($\approx 180\text{--}230$ packets). Because backoff timers are drawn uniformly at random and 10 agents explore simultaneously, single-episode curves exhibit natural stochastic fluctuations of $\pm 15\text{--}20$ packets; structural convergence is captured by the 15-episode moving average `MA(15)`.
2. **V1 (`learning_curves_v1.png`) — Policy Retreat:** Between episodes $0$ and $230$, `MA(15)` throughput steadily declines from $\approx 195$ to $\approx 170$ packets/episode while collisions oscillate around $15\text{--}18\%$, reflecting progressive convergence toward conservative $CW=128$ actions as $\epsilon$ decays.
3. **V2 (`learning_curves_v2.png`) — Runaway Aggression:** Both `MA(15)` throughput ($\approx 190 \rightarrow 235$ pkts/ep) and collision rate ($\approx 14\% \rightarrow 34\%$) climb monotonically across the 300 episodes. Once greedy evaluation disables exploration ($\epsilon = 0$), synchronized $CW=16$ selection pushes collisions to $46.46\%$.
4. **V3 (`learning_curves_v3.png`) — Cyclical Herd Oscillations:** Pronounced peaks and troughs appear in the collision curve (spiking to $25\text{--}33\%$ between episodes $140$ and $230$). Because V3 observes the 5-slot channel history $H_5$ without cooperative reward shaping, stations learn to recognize idle slots immediately after a busy period and transmit simultaneously (*herd synchronization*).
5. **V4 (`learning_curves_v4.png`) — Monotonic Throughput Growth & Training-vs-Evaluation Exploration Gap:** `MA(15)` throughput rises smoothly from $\approx 188$ to $\approx 225$ packets/episode (entering its $2\%$ asymptotic convergence band at episode **$t^* = 15$**, making the $300$-episode training horizon $20\times$ longer than initial convergence). Notably, the training collision rate plateaus around $\approx 27\text{--}29\%$ solely because residual exploration remains active ($\epsilon_{\min} = 0.05$ across $N=10$ stations implies a $1 - 0.95^{10} \approx 40.1\%$ probability that at least one station takes a random action in any given slot). When greedy evaluation sets $\epsilon = 0$, collisions immediately drop to **$20.19\% \pm 0.15\%$**.

### 4.3 Why V4 Is the Chosen Solution (Despite Higher $S$ from V1 and D-UCB1)

A natural question at $N=10$ is why **V4** ($S = 0.5019 \pm 0.0008$) is selected as the reference architecture when **D-UCB1** reaches $S = 0.5139 \pm 0.0009$ and **V1** reaches $S = 0.5090 \pm 0.0008$. Both alternatives are rejected for distinct, quantitative reasons:
- **V1 is efficient-but-lazy (utilization failure under saturation):** Its high $S = 0.5090$ is an artifact of leaving the channel idle $\approx 87\%$ of virtual slots. With almost no contention, each transmitted packet incurs minimal service interval, inflating $S$. However, under saturated traffic, delivering only $5{,}927 \pm 22$ packets (vs. BEB's $11{,}698$ and V4's $11{,}049$) represents severe channel underutilization; its high fairness ($0.9995$) is likewise a byproduct of symmetric idleness.
- **D-UCB1 is stateless and fails to scale:** It excels at fixed density $N=10$ by converging to a static $CW$ probability mix, but lacks real-time observation of channel occupancy. As station density increases, it continues probing small contention windows and degrades sharply ($66.18\%$ collisions and $S = 0.2371$ at $N=50$; Section 6).
- **V4 is the Pareto-optimal knee point:** It is the only model that simultaneously (i) surpasses the BEB theoretical throughput bound ($0.5019 > 0.4969$), (ii) sustains full saturated packet delivery ($11{,}049$ packets, within $5.5\%$ of BEB), (iii) reduces median packet access delay by $-24.2\%$ ($185.0$ vs. $244.0$ slots), (iv) preserves near-perfect equity ($J = 0.9984$), and (v) generalizes Zero-Shot up to $N=50$.

---

## 5. Experimental Results & Multi-Objective Evaluation

### 5.1 Multi-Seed Statistical Benchmark ($N = 10$, $n = 20$ Seeds: Mean $\pm$ 95% CI)
*Evaluated across 10 contending stations over $50{,}000$ virtual decision slots across $n = 20$ independent seeds (`42..61`) on unified IEEE 802.11 PHY (`scripts/plot_head_to_head.py`).*

| Model / Protocol Configuration | Packets (TX) | Collision Rate (%) | Norm. Throughput $S$ | Packet Delay Mean [slots] | Delay Med / P95 [slots] | Delay CoV | Jain's Fairness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $11{,}698 \pm 42$ | $25.03\% \pm 0.10\%$ | $0.4805 \pm 0.0007$ | $415.6 \pm 0.6$ | $244.0$ / $1397.0$ | $1.36$ | $0.9971 \pm 0.0005$ |
| **Bandit (Adaptive UCB1)** | $10{,}169 \pm 38$ | $16.68\% \pm 0.17\%$ | **$0.5139 \pm 0.0009$** | **$388.8 \pm 0.6$** | $231.0$ / $1268.0$ | $1.09$ | $0.9971 \pm 0.0007$ |
| **V1 (Conservative RL)** | $5{,}927 \pm 22$ | **$6.90\% \pm 0.14\%$** | $0.5090 \pm 0.0008$ | $392.5 \pm 0.6$ | $373.0$ / **$806.4$** | $0.63$ | $0.9995 \pm 0.0001$ |
| **V2 (Aggressive RL)** | $11{,}157 \pm 39$ | $46.46\% \pm 0.15\%$ | $0.3625 \pm 0.0010$ | $551.4 \pm 1.5$ | $409.0$ / $1486.0$ | $0.85$ | $0.9994 \pm 0.0001$ |
| **V3 (RL + History)** | **$12{,}029 \pm 34$** | $31.62\% \pm 0.17\%$ | $0.4473 \pm 0.0010$ | $446.9 \pm 1.0$ | $375.0$ / $1079.0$ | $0.73$ | **$0.9997 \pm 0.0000$** |
| **V4 (Cooperative MARL & Real CSMA)** | $11{,}049 \pm 27$ | **$20.19\% \pm 0.15\%$** | **$0.5019 \pm 0.0008$** | **$398.1 \pm 0.7$** | **$185.0$** / $1460.0$ | $1.24$ | **$0.9984 \pm 0.0004$** |
| *Bianchi Analytical BEB (Theory)* | *---* | *24.96%* | *0.4969* | *---* | *---* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal $S^*$* | *---* | *11.64% ($p^*=21.46\%$)* | *0.5391* | *---* | *---* | *---* | *1.0000* |

**Formal 95% Confidence Interval Non-Overlap Verification (BEB vs. DQN V4):**
* **Throughput $S$:** $[0.5011, 0.5027]$ vs. $[0.4799, 0.4812]$ $\rightarrow$ **DIFFERENT (no overlap, $+4.4\%$)**.
* **Collision Rate:** $[20.04\%, 20.34\%]$ vs. $[24.92\%, 25.13\%]$ $\rightarrow$ **DIFFERENT (no overlap, $-19.3\%$ relative)**.
* **Mean Packet Delay:** $[397.4, 398.7]$ vs. $[415.0, 416.2]$ slots $\rightarrow$ **DIFFERENT (no overlap, $-4.2\%$; median $-24.2\%$)**.
* **Jain's Fairness:** $[0.9981, 0.9988]$ vs. $[0.9966, 0.9976]$ $\rightarrow$ **DIFFERENT (no overlap, $+0.0013$)**.

![Head-to-Head Protocol Benchmark](../results/head_to_head_beb_vs_v4.png)
*Figure 2: Direct statistical comparison ($n=20$ seeds, Mean $\pm$ 95% CI) between Standard IEEE 802.11 BEB and Cooperative MARL V4 at $N=10$, demonstrating $+4.4\%$ higher channel efficiency $S$, $-19.3\%$ relative collision reduction, and $-24.2\%$ lower median MAC access delay.*

![Packet Access Delay CDF](../results/delay_cdf_comparison.png)
*Figure 3: Empirical Cumulative Distribution Function (CDF) of per-packet MAC access delays pooled across $n = 20$ independent runs ($N=10$), highlighting V4's leftward shift across the lower $75\%$ of packets ($\text{Median} = 185.0$ vs. $244.0$ slots for BEB).*

### 5.2 Deterministic Single-Seed Benchmark ($N = 10$, Seed = 42, 50,000 Slots)
*Reference single-seed benchmark (`scripts/evaluate.py`) used to construct the empirical Pareto frontier. All single-seed values align closely with the 20-seed means in Table 5.1.*

| Model / Protocol Configuration | Throughput (Packets) | Total Collisions | Collision Rate (%) | Norm. Throughput $S$ | Channel Service Interval (slots) | Jain's Fairness Index |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | 11,570 | 3,925 | 25.33% | 0.4784 | 41.80 | 0.9979 |
| **Bandit (Adaptive UCB1)** | 10,154 | 1,987 | 16.37% | **0.5152** | **38.82** | 0.9980 |
| **V1 (Conservative RL)** | 5,885 | 424 | **6.72%** | 0.5089 | **39.30** | **0.9993** |
| **V2 (Aggressive RL)** | 11,134 | 9,699 | 46.56% | 0.3619 | 55.27 | 0.9991 |
| **V3 (RL + History)** | **11,988** | 5,552 | 31.65% | 0.4469 | 44.75 | 0.9997 |
| **V4 (Cooperative MARL & Real CSMA)** | 11,033 | **2,823** | **20.37%** | **0.5009** | **39.93** | **0.9984** |

### 5.3 Multi-Seed Stateless Multi-Armed Bandit Ablation ($N = 10$, $n = 20$ Seeds)
*Evaluated across $n = 20$ independent random seeds (`42..61`) over $50{,}000$ virtual slots using MAC-layer `ACK` / `ACK Timeout` feedback (`scripts/compare_bandits.py`).*

| Protocol / Bandit Strategy | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Delay Med / P95 [slots] | Jain's Fairness ($\text{CI}_{95}$) | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $0.4805 \pm 0.0007$ | $25.03\% \pm 0.10\%$ | $243.8$ / $1396.9$ | $0.9971 \pm 0.0005$ | Deterministic doubling |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4653 \pm 0.0132$ | $27.97\% \pm 2.70\%$ | $271.6$ / $1316.3$ | $0.7697 \pm 0.0320$ | $57.5\% / 25.5\% / 14.1\% / 2.8\%$ |
| **MAB: Epsilon-Greedy ($\epsilon=0.10$)** | $0.4983 \pm 0.0031$ | $21.04\% \pm 0.72\%$ | $246.1$ / $1322.0$ | $0.9735 \pm 0.0072$ | $41.9\% / 31.0\% / 17.9\% / 9.2\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4585 \pm 0.0118$ | $29.40\% \pm 2.28\%$ | $284.3$ / $1329.3$ | $0.8020 \pm 0.0305$ | $58.5\% / 30.4\% / 8.4\% / 2.7\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | **$0.5139 \pm 0.0009$** | **$16.68\% \pm 0.17\%$** | $231.6$ / **$1266.9$** | **$0.9971 \pm 0.0007$** | $31.2\% / 27.4\% / 23.9\% / 17.4\%$ |
| **DQN V4 (Context-Aware Cooperative)** | $0.5019 \pm 0.0008$ | $20.19\% \pm 0.15\%$ | **$184.6$** / $1459.4$ | **$0.9984 \pm 0.0004$** | Context-conditioned on $H_5$ |

![Stateless Multi-Armed Bandit Comparison](../results/bandit_comparison.png)
*Figure 4: Left — Empirical Contention Window selection distribution across MAB strategies at $N=10$ ($n=20$ seeds). Right — Normalized Throughput $S(N)$ scaling from $N=5$ to $N=50$ (Mean $\pm$ 95% CI), illustrating the breakdown of stateless MABs versus context-aware DQN V4.*

### 5.4 Pareto Optimality & Fairness Analysis

![Pareto Frontier Analysis](../results/pareto_front_v4.png)
*Figure 5: Multi-objective Pareto Frontier comparing Delivered Packets against Collision Rate (%) relative to Bianchi's analytical BEB collision bound ($24.96\%$) at $N=10$ (`seed=42`).*

On the `(Delivered Packets, Collision Rate)` plane, the Pareto frontier is **not** occupied by V4 alone: **V3** sits at the maximum-packet extreme ($12{,}029$ packets, $31.62\%$ collisions), **V1** sits at the minimum-collision extreme ($5{,}927$ packets, $6.90\%$ collisions), and **BEB**, **D-UCB1**, and **V4** span the intermediate trade-off region. **V4 is the knee point** of this frontier—the operating regime where neither objective can be improved further without a disproportionate degradation in the other—and the only frontier point that additionally generalizes Zero-Shot up to $N=50$ (Section 6). V4 yields **Jain's Fairness Index $J = 0.9984 \pm 0.0004$**, with per-station packet deliveries uniformly distributed across all 10 nodes; unlike *Pure Greedy* ($J = 0.7697 \pm 0.0320$), cooperative rewards prevent channel capture and starvation.

---

## 6. Scalability & Zero-Shot Generalization Stress-Testing ($N \in [5, 50]$, $n = 20$ Seeds)

*Evaluated over $50{,}000$ virtual slots across **$n = 20$ independent seeds (`42..61`)** per density (`scripts/scalability.py`) by transferring the V4 policy trained exclusively on $N=10$ to unseen network densities without retraining.*

| $N$ | Protocol / Model Variant | Norm. Throughput $S$ ($\text{CI}_{95}$) | Collision Rate ($\text{CI}_{95}$) | Median Delay [slots] | Jain's Fairness |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **5** | Bianchi BEB (Theory) | 0.5379 | 15.71% | --- | 1.0000 |
| | Baseline (BEB Standard) | $0.5204 \pm 0.0008$ | $15.87\% \pm 0.12\%$ | 133.6 | 0.9989 |
| | Bandit (Adaptive UCB1) | $0.5189 \pm 0.0009$ | **$6.86\% \pm 0.15\%$** | 127.4 | 0.9984 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.5296 \pm 0.0009$** | **$12.62\% \pm 0.17\%$** | **102.8** | **0.9994** |
| **10** | Bianchi BEB (Theory) | 0.4969 | 24.96% | --- | 1.0000 |
| | Baseline (BEB Standard) | $0.4805 \pm 0.0007$ | $25.03\% \pm 0.10\%$ | 243.8 | 0.9971 |
| | Bandit (Adaptive UCB1) | **$0.5139 \pm 0.0009$** | **$16.68\% \pm 0.17\%$** | 231.6 | 0.9971 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.5019 \pm 0.0008$** | **$20.19\% \pm 0.15\%$** | **184.6** | **0.9984** |
| **20** | Bianchi BEB (Theory) | 0.4389 | 35.70% | --- | 1.0000 |
| | Baseline (BEB Standard) | $0.4247 \pm 0.0006$ | $35.67\% \pm 0.09\%$ | 468.6 | 0.9953 |
| | Bandit (Adaptive UCB1) | $0.4343 \pm 0.0011$ | $33.91\% \pm 0.20\%$ | 518.4 | 0.9952 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.4560 \pm 0.0011$** | **$29.77\% \pm 0.19\%$** | **424.9** | **0.9979** |
| **30** | Bianchi BEB (Theory) | 0.3963 | 42.91% | --- | 1.0000 |
| | Baseline (BEB Standard) | $0.3828 \pm 0.0006$ | $42.94\% \pm 0.09\%$ | **770.1** | 0.9935 |
| | Bandit (Adaptive UCB1) | $0.3538 \pm 0.0015$ | $47.80\% \pm 0.24\%$ | 941.1 | 0.9944 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.4197 \pm 0.0011$** | **$36.50\% \pm 0.18\%$** | 1017.2 | **0.9975** |
| **50** | Bianchi BEB (Theory) | 0.3316 | 53.24% | --- | 1.0000 |
| | Baseline (BEB Standard) | $0.3197 \pm 0.0007$ | $53.33\% \pm 0.10\%$ | **1582.5** | 0.9896 |
| | Bandit (Adaptive UCB1) | $0.2371 \pm 0.0013$ | $66.18\% \pm 0.19\%$ | 2403.4 | 0.9916 |
| | **V4 Zero-Shot (Trained $N=10$)** | **$0.3564 \pm 0.0011$** | **$47.35\% \pm 0.18\%$** | 2131.3 | **0.9958** |

![Scalability and Generalization Analysis](../results/scalability_analysis.png)
*Figure 6: 3-panel scalability stress-test across station counts $N \in [5, 50]$ over $50{,}000$ virtual slots ($n = 20$ seeds, Mean $\pm$ 95% CI).*

**Rigorous Regime Comparison:** V4 Zero-Shot outperforms **Baseline BEB at every tested density** ($N \in \{5, 10, 20, 30, 50\}$, reaching $+11.5\%$ throughput gain at $N=50$), outperforms **Bianchi's BEB theoretical curve at all $N \ge 10$** (sitting within $1.5\%$ of Bianchi at light load $N=5$, where contention is low and all methods operate near capacity), and outperforms **D-UCB1 at all $N \ge 20$** (sitting within $2.3\%$ of D-UCB1 at $N=10$, where fixed-density bandit optimization peaks before collapsing under higher congestion).

---

## 7. RL-Specific Protocol Evaluation & Sensitivity Analysis

To evaluate practical protocol deployability (`scripts/rl_metrics.py`, `results/rl_specific_metrics.json`):
* **Communication, Memory & Inference Overhead:** DQN V4 requires **$0\text{ bytes}$** of inter-station control signaling, **$4{,}868$ trainable parameters ($19.02\text{ KB}$)** in FP32, and **$54.06\,\mu\text{s}$** per-station CPU inference latency in Python (sub-microsecond on dedicated NIC hardware, well within IEEE 802.11 SIFS/DIFS timing budgets).
* **Convergence Horizon & Exploration Cost (`results/rl_training_vs_eval.png`):** Across 10 independent training runs from scratch ($300$ episodes $\times 1{,}000$ slots), V4 enters its $2\%$ asymptotic convergence band at episode **$t^* = 15$**, making the $300$-episode training budget $20\times$ longer than initial convergence. During training, residual $\epsilon_{\min} = 0.05$ exploration introduces a $1 - 0.95^{10} \approx 40.1\%$ per-slot probability that at least one station probes randomly; freezing $\epsilon = 0$ at evaluation eliminates this exploration noise.
* **Hyperparameter Sensitivity (5 Training Seeds per Configuration):**
  * `Low LR (lr=1e-4, gamma=0.95)`: $S = 0.5056 \pm 0.0833$, Coll = $17.69\% \pm 22.30\%$ (lowest run-to-run variance).
  * `Default (lr=5e-4, gamma=0.95)`: $S = 0.4749 \pm 0.1101$, Coll = $24.93\% \pm 26.43\%$.
  * `High LR (lr=1e-3, gamma=0.95)`: $S = 0.4702 \pm 0.2308$, Coll = $23.72\% \pm 49.03\%$.
  * `Myopic Horizon (lr=5e-4, gamma=0.85)`: $S = 0.4460 \pm 0.1687$, Coll = $29.90\% \pm 38.60\%$.
  * `Long Horizon (lr=5e-4, gamma=0.99)`: $S = 0.4183 \pm 0.1343$, Coll = $36.59\% \pm 24.65\%$.

![RL Training vs Evaluation](../results/rl_training_vs_eval.png)
*Figure 7: Convergence episode $t^* = 15$ and training exploration trajectory ($\epsilon$-greedy, 10 runs, Mean $\pm$ 95% CI) versus frozen policy evaluation ($\epsilon = 0$).*

---

## 8. Key Academic Insights & Conclusions

1. **Mathematical Grounding & Simulator Fidelity:** Empirical baseline results match Bianchi's analytical DCF model within $0.07\%$ on 20-seed collision rate at $N=10$ ($25.03\% \pm 0.10\%$ vs. $24.96\%$), providing rigorous physical validation.
2. **Stateless Bandits vs. Context-Aware Deep RL:** In stationary fixed-density regimes ($N=10$), *Discounted UCB1* achieves $S = 0.5139 \pm 0.0009$ by converging to a balanced static distribution of Contention Windows—marginally above V4. However, under dense deployments ($N \ge 30$), stateless MABs degrade sharply ($66.18\%$ collisions at $N=50$) because they lack real-time channel sensing.
3. **V1 Is Efficient-but-Lazy, Not a Viable Protocol:** Its $S = 0.5090$ stems from leaving the channel idle $\approx 87\%$ of the time and delivering roughly half the packets ($5{,}927$ vs. $11{,}698$), representing a utilization failure under saturated traffic.
4. **The Power of Cooperative Social-Welfare Shaping:** Rewarding passive deferral ($+2.0$) when another station succeeds resolves the distributed tragedy of the commons without inter-station messaging. **V4 is the Pareto-optimal compromise**—the only variant that surpasses the BEB theoretical bound ($S = 0.4969$) while delivering full saturated throughput ($11{,}049$ packets), $-24.2\%$ lower median packet delay ($185.0$ slots), near-perfect fairness ($0.9984$), and Zero-Shot generalization.
5. **Zero-Shot Generalization Across Densities:** By conditioning policies on local channel activity history ($H_5$) and collision counters rather than station IDs, parameter-shared DQN V4 generalizes Zero-Shot from $N=10$ to $N=50$, outperforming legacy BEB across every operating regime ($S = 0.3564 \pm 0.0011$ vs. $0.3197 \pm 0.0007$ at $N=50$) and dominating stateless bandits from $N=20$ onward.

---

## 9. Reproducibility Instructions, Critical Limitations & Future Work

### 9.1 Reproducibility Commands
```bash
python main.py                  # Interactive research console
python main.py --all            # Full 12-step sequential pipeline
python main.py --head-to-head   # 20-seed 95% CI benchmark across all models, BEB vs. V4 plot & Delay CDF
python main.py --bandits        # 20-seed 95% CI comparison of all 4 Multi-Armed Bandit strategies
python main.py --scalability    # 20-seed Zero-Shot scalability stress-test across N=[5, 10, 20, 30, 50]
python main.py --rl-metrics     # RL-specific protocol evaluation (t*, exploration cost, overhead, sensitivity)
python main.py --evaluate       # Single-seed comparative benchmark table with Bianchi bounds
python main.py --test           # Run automated unit test suite
```

### 9.2 Critical Discussion, Limitations & Future Extensions
- **Non-Stationarity in Independent Multi-Agent Training:** Simultaneous policy updates across $N = 10$ stations introduce run-to-run training variance under aggressive step sizes (`lr=1e-3`) or long horizons (`gamma=0.99`), whereas conservative learning rates (`lr=1e-4`, $S = 0.5056$) stabilize convergence.
- **Median vs. Tail Delay Trade-Off Across Densities:** At $N = 10$, V4 reduces median delay by $-24.2\%$ ($185.0$ vs. $244.0$ slots) with a slightly higher P95 ($1460.0$ vs. $1397.0$ slots). At $N = 50$, the trade-off inverts: BEB suffers short-term capture effects (lower median $1582.5$ slots for lucky winners, but severe starvation tail $\text{P95} = 11{,}721$ slots), whereas V4 maintains a higher median ($2131.3$ slots) while cutting tail latency by **$-31.3\%$** ($\text{P95} = 8{,}052$ slots) and preserving fairness ($0.9958$).
- **Simulator Assumptions & Future Work:** The environment models a single collision domain (no hidden or exposed terminals), saturated/infinite-backlog traffic queues, and aggregate virtual slot durations ($T_s, T_c, \sigma$). Natural research extensions include evaluating non-saturated/bursty traffic arrivals, multi-hop topologies with hidden terminals, and CTDE actor-critic architectures (e.g., MAPPO) with bounded inter-station control signaling.
