# Technical & Academic Project Report: Autonomous Contention Window Optimization in CSMA/CA Networks via Multi-Armed Bandits and Cooperative Deep MARL

**Course:** Autonomous Networking  
**Degree:** Master of Science in Computer Science (*Laurea Magistrale in Informatica*)  
**Institution:** Sapienza University of Rome  
**Author:** Lorenzo  
**Academic Year:** 2026/2027  

---

## Abstract

This project investigates autonomous medium-access optimization for IEEE 802.11 **CSMA/CA** by replacing the rigid **Binary Exponential Backoff (BEB)** rule for Contention Window ($CW$) selection with decentralized learning agents. Three paradigms are compared on a unified 802.11 MAC/PHY simulator validated against **Bianchi's (2000) analytical Markov model**: standard BEB, four stateless Multi-Armed Bandits (MAB), and four iterations of parameter-shared Deep Q-Networks (V1–V4).

The cooperative MARL variant **V4** achieves normalized throughput $S = 0.5031 \pm 0.0022$ at $N=10$ (surpassing the BEB theoretical bound $0.4969$) while delivering full saturated throughput ($11,055 \pm 33$ packets), near-perfect fairness ($J = 0.9982 \pm 0.0008$), and Zero-Shot generalization up to $N=50$. Although the stateless **Discounted UCB1** bandit ($S = 0.5134$) and the conservative **V1** ($S = 0.5096$) reach marginally higher $S$ at fixed $N=10$, both are rejected as final solutions: UCB1 collapses under density scaling ($66.13\%$ collisions at $N=50$), and V1 leaves the channel idle $\approx 87\%$ of virtual slots. **V4** is the Pareto-optimal compromise.

---

## 1. Executive Summary

In dense Wireless Local Area Networks (WLANs), the legacy **Carrier Sense Multiple Access with Collision Avoidance (CSMA/CA)** protocol governed by the **Distributed Coordination Function (DCF)** exhibits severe throughput degradation, channel airtime wastage, and packet collisions under saturated traffic. At the core of standard DCF lies the **Binary Exponential Backoff (BEB)** mechanism, an uncoordinated, stateless heuristic that blindly doubles the Contention Window ($CW$) upon a collision and resets it to $CW_{\min}$ upon successful transmission.

This project investigates the design, implementation, and empirical validation of autonomous medium access optimization across three paradigms: **Deterministic Protocol Heuristics (BEB)**, **Stateless Multi-Armed Bandits (MAB)**, and **Context-Aware Multi-Agent Reinforcement Learning (MARL)** with parameter-shared Independent Deep Q-Networks (IDQN).

Through rigorous comparative evaluation on unified IEEE 802.11 physical airtime models ($T_s = 30$, $T_c = 26$, $T_{\text{payload}} = 20$, $\sigma = 1$) and mathematical validation against **Bianchi's (2000) analytical 2D Markov chain model**, we demonstrate:
1. **IEEE 802.11 DCF Standard BEB:** Delivers a 5-seed empirical collision rate of **$24.99\% \pm 0.30\%$** and normalized throughput $S = 0.4809 \pm 0.0021$ at $N=10$, matching Bianchi's analytical predictions ($24.96\%$ and $S = 0.4969$) within $0.03\%$ collision error.
2. **Stateless Multi-Armed Bandits (Greedy, $\epsilon$-Greedy, Optimistic Init, D-UCB1):** Operating strictly on local MAC-layer `ACK` vs. `ACK Timeout` outcomes without channel history, **Discounted UCB1** achieves $S = 0.5134 \pm 0.0020$ ($16.81\% \pm 0.35\%$ collisions) at fixed $N=10$ by learning a balanced $CW$ mix, whereas *Pure Greedy* suffers severe channel capture (Fairness $= 0.7752$) and *Optimistic Initial Values* over-selects aggressive windows ($28.42\%$ collisions). However, all stateless MABs degrade sharply at high station densities (**$66.13\%$ collisions at $N=50$**) due to the lack of temporal carrier sensing.
3. **V1 through V3 Deep RL Exploration:** Highlights fundamental multi-agent failure modes: risk-aversion collapse in V1 ($6.70\% \pm 0.19\%$ collisions but $\approx 50\%$ fewer packets delivered), tragedy of the commons in V2 ($46.64\% \pm 0.21\%$ collisions), and representation capacity limits without cooperative incentives in V3.
4. **V4 Cooperative MARL with Physical Carrier Sensing:** Decisively breaks the selfish Pareto barrier. By combining realistic carrier-sense countdown freezing with a social-welfare cooperative reward, V4 achieves **$S = 0.5031 \pm 0.0022$** ($+4.6\%$ over BEB, surpassing the BEB theoretical bound), reduces collisions by **$-20.1\%$** relative ($19.95\% \pm 0.40\%$), lowers access delay by **$-4.4\%$** ($39.76 \pm 0.17$ slots), and maintains near-perfect equity (**Jain's Fairness Index = $0.9982 \pm 0.0008$**). While UCB1 ($S = 0.5134$) and V1 ($S = 0.5096$) show marginally higher $S$ at fixed $N=10$, both are rejected: UCB1 is stateless and collapses at scale, while V1 leaves the channel idle $\approx 87\%$ of the time, delivering only $5,918$ packets (a utilization failure under saturation). V4 is the Pareto-optimal design—the only variant that surpasses the BEB theoretical bound while delivering full throughput, low delay, fairness, and Zero-Shot generalization.
5. **Scalability & Zero-Shot Generalization Stress-Testing ($N \in [5, 50]$):** The V4 policy trained strictly on $N=10$ is transferred without retraining over $50,000$ virtual slots. V4 **outperforms Baseline BEB at every density**, and dominates both Bianchi's BEB theory from $N \ge 10$ onward and Bandit UCB1 from $N \ge 20$ onward (staying within $1.4\%$ of Bianchi's bound at light density $N=5$, and within $2.8\%$ of UCB1's fixed-density optimum at $N=10$), while maintaining bounded MAC access delay ($55.66$ slots at $N=50$ vs. $62.76$ for BEB and $84.24$ for UCB1).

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
and the **Average Packet Access Delay** $\bar{D}$ is:
$$\bar{D} = \frac{T_{\text{elapsed}}}{N_{\text{success}}}$$
Note that with $T_{\text{payload}} = 20.0$ slots, this yields the exact mathematical identity:
$$S = \frac{20.0}{\bar{D}}$$
which serves as an internal consistency invariant across all reported benchmark tables.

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
For $N=10$ stations, this gives $\tau^* \approx 0.0277$ and the theoretical ceiling **$S^* \approx 0.5391$**. At this optimal operating point, the conditional collision probability perceived by a transmitting station is **$p^* = 1 - (1 - \tau^*)^{N-1} \approx 22.33\%$**—lower than BEB's operating point ($p \approx 24.96\%$), though not zero: the theoretical ceiling is achieved by moderating collisions while keeping the channel busy with useful payloads, rather than eliminating collisions via excessive idleness.

---

## 3. Learning Agent Architectures

### 3.1 Decentralized Stateless Multi-Armed Bandits (MAC-Layer Feedback)
To bridge static heuristics (BEB) and context-aware MARL (DQN), we implement four decentralized Multi-Armed Bandit controllers (`src/csma_rl/agents/mab_agent.py`). Crucially, these agents operate purely on **physical MAC-layer feedback** emitted by `CSMAEnv` (`tx_outcomes`: $+1$ on MAC `ACK`, $-1$ on `ACK Timeout`) without inspecting RL rewards or shared channel history.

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
For stateful, context-aware reinforcement learning, all $N$ stations share a single policy network $\theta$ (`input -> 64 -> 64 -> 4` MLP), executing decentralized inferences based on local observations:
$$a_t^i = \arg\max_{a} Q(o_t^i, a; \theta)$$
Experiences $(o_t^i, a_t^i, r_t^i, o_{t+1}^i, d_t)$ are pooled into a centralized Replay Buffer $\mathcal{D}$ of capacity $20,000$. Optimization minimizes the Mean Squared Bellman Error:
$$\mathcal{L}(\theta) = \mathbb{E}_{\mathcal{D}} \left[ \left( r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2 \right]$$
Parameter sharing keeps memory complexity constant ($O(1)$ network regardless of $N$) while preserving fully decentralized execution at inference time.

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
Standard BEB achieves $S = 0.4809 \pm 0.0021$ with a collision rate of $24.99\% \pm 0.30\%$. Because $CW$ resets to 16 immediately upon success, contending stations repeatedly re-enter high-contention states, creating chronic packet collisions.

#### 2. Stateless Multi-Armed Bandits: Exploration vs. Non-Stationarity
Without observing the channel history vector $H_5$, bandit strategies exhibit distinct multi-agent dynamics:
- **Pure Greedy** locks onto the first successful arm ($CW=16$), causing asymmetric *channel capture* (Jain's Fairness drops to $0.7752$).
- **Optimistic Initial Values** drives all stations toward small contention windows ($48.5\%$ on $CW=16$, $39.6\%$ on $CW=32$), inflating collisions to $28.42\%$.
- **Constant $\epsilon$-Greedy** prevents permanent lock-in via $10\%$ random exploration, restoring fairness ($0.9736$) and outperforming BEB ($S = 0.4950$).
- **Discounted UCB1** spreads selections smoothly across all windows ($32.2\% / 27.6\% / 23.0\% / 17.2\%$), approximating Bianchi's optimal mean window for $N=10$ ($S = 0.5134$). However, because it lacks real-time carrier sense history, it cannot defer when $N$ increases.

#### 3. V1 (Conservative RL): The Risk-Aversion Trap
In V1, collision penalties $(-1.0)$ outweigh the expected gain of transmitting in dense traffic ($p > 0.5$). Nodes learn to select $CW=128$, collapsing packet throughput to only $5,918 \pm 52$ packets ($\approx 50\%$ of baseline) while leaving the channel idle roughly $87\%$ of virtual slots.

#### 4. V2 (Aggressive RL): The Tragedy of the Commons
V2 boosted success to $+10.0$ and penalized idle slots by $-0.1$. Stations persistently select $CW=16$, triggering **$46.64\% \pm 0.21\%$ collisions**, inflating access delay to $55.35 \pm 0.20$ slots/pkt and degrading throughput to $S = 0.3613 \pm 0.0013$.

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
1. **Episodic Variance vs. Moving Average `MA(15)`:** Each training episode spans $1,000$ virtual slots ($\approx 180\text{--}230$ packets). Because backoff timers are drawn uniformly at random and 10 agents explore simultaneously, single-episode curves exhibit natural stochastic fluctuations of $\pm 15\text{--}20$ packets; structural convergence is captured by the 15-episode moving average `MA(15)`.
2. **V1 (`learning_curves_v1.png`) — Policy Retreat:** Between episodes $0$ and $230$, `MA(15)` throughput steadily declines from $\approx 195$ to $\approx 170$ packets/episode while collisions oscillate around $15\text{--}18\%$, reflecting progressive convergence toward conservative $CW=128$ actions as $\epsilon$ decays.
3. **V2 (`learning_curves_v2.png`) — Runaway Aggression:** Both `MA(15)` throughput ($\approx 190 \rightarrow 235$ pkts/ep) and collision rate ($\approx 14\% \rightarrow 34\%$) climb monotonically across the 300 episodes. Once greedy evaluation disables exploration ($\epsilon = 0$), synchronized $CW=16$ selection pushes collisions to $46.64\%$.
4. **V3 (`learning_curves_v3.png`) — Cyclical Herd Oscillations:** Pronounced peaks and troughs appear in the collision curve (spiking to $25\text{--}33\%$ between episodes $140$ and $230$). Because V3 observes the 5-slot channel history $H_5$ without cooperative reward shaping, stations learn to recognize idle slots immediately after a busy period and transmit simultaneously (*herd synchronization*).
5. **V4 (`learning_curves_v4.png`) — Monotonic Throughput Growth & Training-vs-Evaluation Exploration Gap:** `MA(15)` throughput rises smoothly from $\approx 188$ to $\approx 225$ packets/episode and stabilizes after episode $150$. Notably, the training collision rate plateaus around $\approx 27\text{--}29\%$ solely because residual exploration remains active ($\epsilon_{\min} = 0.05$ across $N=10$ stations implies a $1 - 0.95^{10} \approx 40.1\%$ probability that at least one station takes a random action in any given slot). When greedy evaluation sets $\epsilon = 0$, collisions immediately drop to **$19.95\% \pm 0.40\%$**.

### 4.3 Why V4 Is the Chosen Solution (Despite Higher $S$ from V1 and D-UCB1)

A natural question at $N=10$ is why **V4** ($S = 0.5031$) is selected as the reference architecture when **D-UCB1** reaches $S = 0.5134$ and **V1** reaches $S = 0.5096$. Both alternatives are rejected for distinct, quantitative reasons:
- **V1 is efficient-but-lazy (utilization failure under saturation):** Its high $S = 0.5096$ is an artifact of leaving the channel idle $\approx 87\%$ of virtual slots. With almost no contention, each transmitted packet incurs minimal delay ($\bar{D} = 39.25$ slots), inflating the ratio $S = 20 / \bar{D}$. However, under saturated traffic, delivering only $5,918 \pm 52$ packets (vs. BEB's $11,733$ and V4's $11,055$) represents severe channel underutilization; its high fairness ($0.9993$) is likewise a byproduct of symmetric idleness.
- **D-UCB1 is stateless and fails to scale:** It excels at fixed density $N=10$ by converging to a static $CW$ probability mix, but lacks real-time observation of channel occupancy. As station density increases, it continues probing small contention windows and degrades sharply ($66.13\%$ collisions and $S = 0.2374$ at $N=50$; Section 6).
- **V4 is the Pareto-optimal knee point:** It is the only model that simultaneously (i) surpasses the BEB theoretical throughput bound ($0.5031 > 0.4969$), (ii) sustains full saturated packet delivery ($11,055$ packets, within $5.8\%$ of BEB), (iii) lowers access delay ($39.76 < 41.59$ slots), (iv) preserves near-perfect equity ($J = 0.9982$), and (v) generalizes Zero-Shot up to $N=50$.

---

## 5. Experimental Results & Multi-Objective Evaluation

### 5.1 Multi-Seed Statistical Benchmark ($N = 10$, 5 Seeds: Mean $\pm$ Std)
*Evaluated across 10 contending stations over $50,000$ virtual decision slots across 5 independent seeds (`[42, 100, 2026, 777, 999]`) on unified IEEE 802.11 PHY (`scripts/plot_head_to_head.py`).*

| Model / Protocol Configuration | Packets (TX) | Collision Rate (%) | Norm. Throughput $S$ | Avg Delay (slots) | Jain's Fairness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $11,733 \pm 137$ | $24.99\% \pm 0.30\%$ | $0.4809 \pm 0.0021$ | $41.59 \pm 0.18$ | $0.9983 \pm 0.0005$ |
| **Bandit (Adaptive UCB1)** | $10,200 \pm 100$ | $16.81\% \pm 0.35\%$ | **$0.5134 \pm 0.0020$** | **$38.96 \pm 0.15$** | $0.9970 \pm 0.0006$ |
| **V1 (Conservative RL)** | $5,918 \pm 52$ | **$6.70\% \pm 0.19\%$** | $0.5096 \pm 0.0014$ | $39.25 \pm 0.11$ | $0.9993 \pm 0.0005$ |
| **V2 (Aggressive RL)** | $11,115 \pm 53$ | $46.64\% \pm 0.21\%$ | $0.3613 \pm 0.0013$ | $55.35 \pm 0.20$ | $0.9992 \pm 0.0002$ |
| **V3 (RL + History)** | **$12,012 \pm 69$** | $31.77\% \pm 0.48\%$ | $0.4464 \pm 0.0028$ | $44.81 \pm 0.28$ | **$0.9997 \pm 0.0001$** |
| **V4 (Cooperative MARL & Real CSMA)** | $11,055 \pm 33$ | **$19.95\% \pm 0.40\%$** | **$0.5031 \pm 0.0022$** | **$39.76 \pm 0.17$** | **$0.9982 \pm 0.0008$** |
| *Bianchi Analytical BEB (Theory)* | *---* | *24.96%* | *0.4969* | *---* | *1.0000* |
| *Bianchi Theoretical Optimal $S^*$* | *---* | *22.33% ($p^*$)* | *0.5391* | *---* | *1.0000* |

![Head-to-Head Protocol Benchmark](../results/head_to_head_beb_vs_v4.png)
*Figure 2: Direct statistical comparison (5-seed Mean $\pm$ Std) between Standard IEEE 802.11 BEB and Cooperative MARL V4 at $N=10$, demonstrating $+4.6\%$ higher channel efficiency $S$, $-20.1\%$ relative collision reduction, and $-4.4\%$ lower access delay.*

### 5.2 Deterministic Single-Seed Benchmark ($N = 10$, Seed = 42, 50,000 Slots)
*Reference single-seed benchmark (`scripts/evaluate.py`) used to construct the empirical Pareto frontier. All single-seed values fall within $\approx 1\sigma$ of the multi-seed means in Table 5.1.*

| Model / Protocol Configuration | Throughput (Packets) | Total Collisions | Collision Rate (%) | Norm. Throughput $S$ | Avg Delay (slots) | Jain's Fairness Index |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | 11,570 | 3,925 | 25.33% | 0.4784 | 41.80 | 0.9979 |
| **Bandit (Adaptive UCB1)** | 10,154 | 1,992 | 16.40% | **0.5151** | **38.83** | 0.9971 |
| **V1 (Conservative RL)** | 5,885 | 424 | **6.72%** | 0.5089 | **39.30** | **0.9993** |
| **V2 (Aggressive RL)** | 11,134 | 9,699 | 46.56% | 0.3619 | 55.27 | 0.9991 |
| **V3 (RL + History)** | **11,988** | 5,552 | 31.65% | 0.4469 | 44.75 | 0.9997 |
| **V4 (Cooperative MARL & Real CSMA)** | 11,033 | **2,823** | **20.37%** | **0.5009** | **39.93** | **0.9984** |

### 5.3 Multi-Seed Stateless Multi-Armed Bandit Ablation ($N = 10$, 5 Seeds)
*Evaluated across 5 independent random seeds (`[42, 100, 2026, 777, 999]`) over $50,000$ virtual slots using MAC-layer `ACK` / `ACK Timeout` feedback (`scripts/compare_bandits.py`).*

| Protocol / Bandit Strategy | Norm. Throughput $S$ | Collision Rate (%) | Avg Delay (slots) | Jain's Fairness | Learned CW Mix ($16 / 32 / 64 / 128$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (BEB Standard)** | $0.4809 \pm 0.0021$ | $24.99\% \pm 0.30\%$ | $41.59 \pm 0.18$ | 0.9983 | Deterministic doubling |
| **MAB: Pure Greedy ($Q_0=0, \epsilon=0$)** | $0.4779 \pm 0.0217$ | $25.36\% \pm 5.01\%$ | $41.93 \pm 1.82$ | 0.7752 | $45.4\% / 33.3\% / 18.1\% / 3.2\%$ |
| **MAB: Epsilon-Greedy ($\epsilon=0.10$)** | $0.4950 \pm 0.0058$ | $21.76\% \pm 1.37\%$ | $40.41 \pm 0.48$ | 0.9736 | $44.9\% / 29.5\% / 16.7\% / 8.9\%$ |
| **MAB: Optimistic Init ($Q_0=2.0$)** | $0.4637 \pm 0.0205$ | $28.42\% \pm 4.00\%$ | $43.22 \pm 1.94$ | 0.8363 | $48.5\% / 39.6\% / 10.7\% / 1.3\%$ |
| **MAB: Discounted UCB1 ($c=1.4$)** | **$0.5134 \pm 0.0020$** | **$16.81\% \pm 0.35\%$** | **$38.96 \pm 0.15$** | **0.9970** | $32.2\% / 27.6\% / 23.0\% / 17.2\%$ |
| **DQN V4 (Context-Aware Cooperative)** | $0.5031 \pm 0.0022$ | $19.95\% \pm 0.40\%$ | $39.76 \pm 0.17$ | **0.9982** | Context-conditioned on $H_5$ |

![Stateless Multi-Armed Bandit Comparison](../results/bandit_comparison.png)
*Figure 3: Left — Empirical Contention Window selection distribution across MAB strategies at $N=10$. Right — Normalized Throughput $S(N)$ scaling from $N=5$ to $N=50$, illustrating the breakdown of stateless MABs versus context-aware DQN V4.*

### 5.4 Pareto Optimality & Fairness Analysis

![Pareto Frontier Analysis](../results/pareto_front_v4.png)
*Figure 4: Multi-objective Pareto Frontier comparing Delivered Packets against Collision Rate (%) relative to Bianchi's analytical BEB collision bound ($24.96\%$) at $N=10$ (`seed=42`).*

On the `(Delivered Packets, Collision Rate)` plane, the Pareto frontier is **not** occupied by V4 alone: **V3** sits at the maximum-packet extreme ($12,012$ packets, $31.77\%$ collisions), **V1** sits at the minimum-collision extreme ($5,918$ packets, $6.70\%$ collisions), and **BEB**, **D-UCB1**, and **V4** span the intermediate trade-off region. **V4 is the knee point** of this frontier—the operating regime where neither objective can be improved further without a disproportionate degradation in the other—and the only frontier point that additionally generalizes Zero-Shot up to $N=50$ (Section 6). V4 yields **Jain's Fairness Index $J = 0.9982 \pm 0.0008$**, with per-station packet deliveries uniformly distributed across all 10 nodes; unlike *Pure Greedy* ($J = 0.7752$), cooperative rewards prevent channel capture and starvation.

---

## 6. Scalability & Zero-Shot Generalization Stress-Testing ($N \in [5, 50]$)

*Evaluated over $50,000$ virtual slots (`seed=42`, `scripts/scalability.py`) by transferring the V4 policy trained exclusively on $N=10$ to unseen network densities without retraining. Extending the evaluation horizon from $30,000$ to $50,000$ slots provides statistical parity with the $N=10$ benchmark and allows D-UCB1 a longer online adaptation window (`66.13%` collisions at $N=50$).*

| $N$ | Protocol / Model Variant | Normalized Throughput $S$ | Collision Rate (%) | Avg Delay (slots) | Jain's Fairness |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **5** | Bianchi BEB (Theory) | 0.5379 | 15.71% | --- | 1.0000 |
| | Baseline (BEB Standard) | 0.5185 | 16.14% | 38.57 | 0.9986 |
| | Bandit (Adaptive UCB1) | 0.5183 | **6.63%** | 38.59 | 0.9985 |
| | **V4 Zero-Shot (Trained $N=10$)** | **0.5303** | **12.54%** | **37.71** | **0.9991** |
| **10** | Bianchi BEB (Theory) | 0.4969 | 24.96% | --- | 1.0000 |
| | Baseline (BEB Standard) | 0.4784 | 25.33% | 41.80 | 0.9979 |
| | Bandit (Adaptive UCB1) | **0.5152** | **16.37%** | **38.82** | 0.9980 |
| | **V4 Zero-Shot (Trained $N=10$)** | **0.5009** | **20.37%** | **39.93** | **0.9984** |
| **20** | Bianchi BEB (Theory) | 0.4389 | 35.70% | --- | 1.0000 |
| | Baseline (BEB Standard) | 0.4228 | 35.96% | 47.30 | 0.9940 |
| | Bandit (Adaptive UCB1) | 0.4343 | 33.93% | 46.05 | 0.9961 |
| | **V4 Zero-Shot (Trained $N=10$)** | **0.4507** | **30.64%** | **44.37** | **0.9984** |
| **30** | Bianchi BEB (Theory) | 0.3963 | 42.91% | --- | 1.0000 |
| | Baseline (BEB Standard) | 0.3825 | 43.00% | 52.29 | 0.9923 |
| | Bandit (Adaptive UCB1) | 0.3569 | 47.34% | 56.04 | 0.9957 |
| | **V4 Zero-Shot (Trained $N=10$)** | **0.4193** | **36.56%** | **47.69** | **0.9974** |
| **50** | Bianchi BEB (Theory) | 0.3316 | 53.24% | --- | 1.0000 |
| | Baseline (BEB Standard) | 0.3187 | 53.49% | 62.76 | 0.9896 |
| | Bandit (Adaptive UCB1) | 0.2374 | 66.13% | 84.24 | 0.9890 |
| | **V4 Zero-Shot (Trained $N=10$)** | **0.3593** | **46.88%** | **55.66** | **0.9969** |

![Scalability and Generalization Analysis](../results/scalability_analysis.png)
*Figure 5: 3-panel scalability stress-test across station counts $N \in [5, 50]$ over $50,000$ virtual slots.*

**Rigorous Regime Comparison:** V4 Zero-Shot outperforms **Baseline BEB at every tested density** ($N \in \{5, 10, 20, 30, 50\}$), outperforms **Bianchi's BEB theoretical curve at all $N \ge 10$** (sitting within $1.4\%$ of Bianchi at light load $N=5$, where contention is low and all methods operate near capacity), and outperforms **D-UCB1 at all $N \ge 20$** (sitting within $2.8\%$ of D-UCB1 at $N=10$, where fixed-density bandit optimization peaks before collapsing under higher congestion).

---

## 7. Key Academic Insights & Conclusions

1. **Mathematical Grounding & Simulator Fidelity:** Empirical baseline results match Bianchi's analytical DCF model within $0.03\%$ on multi-seed collision rate at $N=10$ ($24.99\%$ vs. $24.96\%$), providing rigorous physical validation.
2. **Stateless Bandits vs. Context-Aware Deep RL:** In stationary fixed-density regimes ($N=10$), *Discounted UCB1* achieves $S = 0.5134 \pm 0.0020$ by converging to a balanced static distribution of Contention Windows—marginally above V4. However, under dense deployments ($N \ge 30$), stateless MABs degrade sharply ($66.13\%$ collisions and $84.24$ slots delay at $N=50$) because they lack real-time channel sensing.
3. **V1 Is Efficient-but-Lazy, Not a Viable Protocol:** Its $S = 0.5096$ stems from leaving the channel idle $\approx 87\%$ of the time and delivering roughly half the packets ($5,918$ vs. $11,733$), representing a utilization failure under saturated traffic.
4. **The Power of Cooperative Social-Welfare Shaping:** Rewarding passive deferral ($+2.0$) when another station succeeds resolves the distributed tragedy of the commons without inter-station messaging. **V4 is the Pareto-optimal compromise**—the only variant that surpasses the BEB theoretical bound ($S = 0.4969$) while delivering full saturated throughput ($11,055$ packets), low access delay ($39.76$ slots), near-perfect fairness ($0.9982$), and Zero-Shot generalization.
5. **Zero-Shot Generalization Across Densities:** By conditioning policies on local channel activity history ($H_5$) and collision counters rather than station IDs, parameter-shared DQN V4 generalizes Zero-Shot from $N=10$ to $N=50$, outperforming legacy BEB across every operating regime ($S = 0.3593$ vs. $0.3187$ at $N=50$) and dominating stateless bandits from $N=20$ onward.

---

## 8. Reproducibility Instructions, Limitations & Future Work

### 8.1 Reproducibility Commands
```bash
python main.py                  # Interactive research console
python main.py --all            # Full sequential pipeline (Baseline -> Bandit -> V1..V4 -> Plot -> MABs -> Head-to-Head)
python main.py --head-to-head   # 5-seed statistical benchmark across all models & BEB vs. V4 plot
python main.py --bandits        # Multi-seed comparison of all 4 Multi-Armed Bandit strategies
python main.py --scalability    # Zero-Shot scalability stress-test across N=[5, 10, 20, 30, 50]
python main.py --evaluate       # Single-seed comparative benchmark table with Bianchi bounds
python main.py --test           # Run all 16 automated unit tests
```

### 8.2 Known Limitations & Future Extensions
- **Simulator Assumptions:** The environment models a single collision domain (no hidden or exposed terminals), saturated/infinite-backlog traffic queues, and aggregate virtual slot durations ($T_s, T_c, \sigma$).
- **Future Work:** Natural research extensions include evaluating non-saturated/bursty traffic arrivals, multi-hop topologies with hidden terminals, and CTDE actor-critic architectures (e.g., MAPPO) with bounded inter-station control signaling.
