# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

---

## 1. Il Problema: Come funziona il Wi-Fi e perché va in crisi?

Quando più dispositivi (smartphone, laptop, sensori IoT) sono collegati allo stesso Access Point Wi-Fi, condividono **un unico canale radio**. Se due dispositivi trasmettono nello stesso istante, i loro segnali radio si sovrappongono e si distruggono a vicenda: si verifica una **collisione**, ed entrambi i pacchetti vanno ritrasmessi.

Per evitare questo caos senza avere un "vigile" centrale che assegna i turni a ogni microsecondo, lo standard **IEEE 802.11 (Wi-Fi)** utilizza una modalità distribuita chiamata **DCF (Distributed Coordination Function)** basata sul protocollo **CSMA/CA** (*Carrier Sense Multiple Access with Collision Avoidance*).

### Come funziona il meccanismo standard (BEB — Binary Exponential Backoff)
1. **Ascolto del canale (*Carrier Sense*):** Prima di trasmettere, ogni nodo ascolta il mezzo radio per un breve intervallo di guardia chiamato **DIFS**.
2. **Estrazione del timer di attesa (*Backoff*):** Se il canale è libero, il nodo non trasmette subito (altrimenti tutti i nodi in attesa trasmetterebbero contemporaneamente appena il canale si libera!), ma sceglie un numero intero casuale $b$ compreso tra $0$ e $CW - 1$:
   $$b \in \{0, 1, \dots, CW - 1\}$$
   coerente con il modello analitico di Bianchi ($\mathbb{E}[b] = (CW - 1)/2$).
3. **Conto alla rovescia e congelamento (*Backoff Freezing*):**
   * Ogni volta che il canale resta libero per uno slot elementare ($\sigma$), il nodo decrementa $b$ di $1$.
   * Se un altro nodo inizia a trasmettere prima che $b$ arrivi a zero, tutti gli altri nodi **congelano il proprio contatore** (*Carrier Sense Freezing*) finché il canale non torna libero.
4. **Trasmissione ed esito:** Quando $b = 0$, il nodo trasmette il pacchetto:
   * **Successo:** Se nessun altro nodo aveva $b = 0$ in quello stesso slot, il destinatario risponde con un pacchetto di conferma (**ACK**). Il mittente riporta la propria finestra al valore minimo: $CW = CW_{\min} = 16$.
   * **Collisione:** Se due o più nodi raggiungono $b = 0$ nello stesso istante, non arriva alcun **ACK** (*ACK Timeout*). Entrambi i nodi raddoppiano la propria finestra per ridurre la probabilità di scontrarsi di nuovo: $CW \leftarrow \min(2 \cdot CW, 1024)$ ($6$ stadi di raddoppio, $m = 6$).

### Perché lo standard BEB ha dei limiti?
Il meccanismo BEB è **rigido, deterministico e privo di memoria**:
* **Reset miope:** Dopo un solo pacchetto andato a buon fine, il nodo riporta subito $CW = 16$, anche se ci sono 30 o 50 dispositivi in rete che stanno lottando per trasmettere. Questo provoca una raffica continua di collisioni.
* **Nessuna percezione della congestione:** Il nodo non osserva quanto spesso il canale è occupato; reagisce solo alle proprie collisioni individuali.
* **Cattura temporanea del canale ad alta densità:** Quando molti nodi raddoppiano fino a $CW = 1024$, i nodi sfortunati restano bloccati su finestre enormi mentre chi ha appena vinto trasmette ripetutamente con $CW = 16$, degradando l'equità (fairness).

**L'idea centrale del progetto:** Mantenere intatte tutte le regole fisiche del protocollo CSMA/CA (ascolto del canale, congelamento del timer, gestione delle collisioni), ma sostituire la regola fissa con cui il nodo sceglie la dimensione della $CW \in \{16, 32, 64, 128\}$ usando **agenti intelligenti decentralizzati**.

---

## 2. Metodologia di Valutazione e Fisica del Canale (Rigore vs. Astrazioni)

### Scelta delle Tecniche di Valutazione (Analytical + Simulation)
Nella valutazione delle reti esistono tre approcci: *Analytical Modeling*, *Simulation* e *Measurement* su testbed fisico. In questo progetto integriamo **Analytical Modeling** e **Discrete-Event Slotted Simulation**:
* **Perché escludiamo *Measurement* su hardware reale:** (1) *Controllabilità e Fattibilità*: modificare $CW$ slot-by-slot richiede patch al firmware Wi-Fi/mac80211 e non permette di isolare fino a 50 stazioni sature senza interferenze esterne; (2) *Ripetibilità*: la simulazione consente di testare tutti gli algoritmi sugli stessi identici 30 seed casuali (`42..71`).
* **Perché usiamo entrambe *Analytical* e *Simulation*:** Il modello analitico di **Bianchi (2000)** valida la fisica del simulatore e fissa il tetto teorico massimo $S^*$, ma è trattabile in forma chiusa solo per protocolli stazionari memoryless (BEB); quando $CW$ dipende dallo storico non-Markoviano del canale ($H_5$) e dall'apprendimento simultaneo di $N$ agenti, la simulazione discreta diventa indispensabile.

### Focus su V4 negli stress-test e nelle ablazioni a 30 seed
Nelle tabelle comparative complessive (`benchmark_results.json` e `multiseed_benchmark.json`) e nella frontiera di Pareto (`pareto_front_v4.png`) includiamo tutte le varianti (`V1`–`V4`) insieme a **BEB** e **Bandit (UCB1)** per documentare l'evoluzione delle versioni DQN. Negli approfondimenti a **30 seed** (scalabilità $N=5\dots 50$, regime non-stazionario $5 \to 25 \to 10$, ablazione su $\gamma$ e analisi di $\varepsilon$/convergenza), il confronto si concentra su **DQN V4** contro baseline classici e bandit, perché **V4** è l'unica versione DQN completa che integra storico del canale e meccanismo cooperativo/*congestion-aware* senza dover moltiplicare su tutte le versioni intermedie il costo delle campagne multi-seed a 30 seed.

### Tempi fisici normalizzati ($\sigma = 1$) e rimozione del transiente
Per rendere i risultati scientificamente validi, il simulatore (`src/csma_rl/envs/csma_env.py`) riproduce le asimmetrie temporali reali dell'IEEE 802.11 DCF:
* **Slot vuoto ($\sigma = 1.0$):** Se nessuno trasmette, passa solo un breve slot di silenzio (es. $9\,\mu\text{s}$ in 802.11a/g). Costa pochissimo tempo.
* **Trasmissione riuscita ($T_s = 30.0\,\sigma$):** Occupa il canale per $\text{DIFS} + \text{Header} + \text{Payload} + \text{SIFS} + \text{ACK}$. Di questi 30 slot, **$T_{\text{payload}} = 20.0\,\sigma$** sono dati utili effettivi.
* **Collisione ($T_c = 26.0\,\sigma$):** Occupa il canale per $\text{DIFS} + \text{Header} + \text{Payload} + \text{ACK Timeout}$. Brucia quasi lo stesso tempo di una trasmissione riuscita, ma **produce zero dati utili**.
* **Warm-up a regime (`warmup_steps = 1000`):** Su tutte le simulazioni di valutazione (`max_steps >= 5000`), i primi **$1{,}000$ eventi decisionali** di transiente iniziale vengono automaticamente scartati azzerando contatori di trasmissione, tempo trascorso e ritardi prima di raccogliere i dati a regime (sugli altri $49{,}000$ eventi decisionali, o $29{,}000$ in `--experiments`).

### Metriche Misurate (Non-redundancy, Completeness, Low variability)
1. **Throughput totale (Pacchetti) e Tasso Fisico ($\text{pkt}/1.000\,\sigma$):** Numero complessivo di pacchetti consegnati sul budget fisso di `49.000` step-evento a regime. Poiché ogni step-evento ha durata fisica variabile ($\sigma=1$, $T_s=30\sigma$, $T_c=26\sigma$), i `49.000` step di BEB coprono un tempo fisico maggiore (`~477.000 σ`) rispetto a V4 (`~229.000 σ`) nella media sui 30 seed: normalizzando sul tempo fisico ($\text{pkt}/1.000\,\sigma = 50 \cdot S$), su 30 seed **V4** consegna **`25,50 pkt/1.000 σ`** (`25,56` a `seed=42`) contro i **`25,08 pkt/1.000 σ`** di BEB (`25,01` a `seed=42`), coerente con $S = 0,5099$ vs $0,5017$.
2. **Collision Rate (%):** Percentuale di tentativi di trasmissione finiti in collisione:
   $$\text{Collision Rate} = \frac{N_{\text{collisioni}}}{N_{\text{successi}} + N_{\text{collisioni}}} \times 100$$
3. **Normalized Airtime Throughput ($S$):** La metrica più importante nelle reti wireless. Indica la frazione di tempo fisico totale speso a inviare **dati utili** (misura l'efficienza fisica del canale):
   $$S = \frac{N_{\text{successi}} \times T_{\text{payload}}}{T_{\text{totale trascorso}}}$$
4. **Packet MAC Access Delay ($D_k$ — Mean, Median P50, P05/P95, CoV, CDF):** Tempo trascorso dal singolo pacchetto dal momento in cui arriva in testa alla coda fino alla ricezione dell'ACK. Poiché la distribuzione dei ritardi MAC è fortemente asimmetrica (*right-skewed*, con Coefficient of Variation $\text{CoV} = \sigma / \mu = 3.49$ per BEB contro $0.63$ per V4), riportiamo media ($\text{Mean} \pm \text{CI}_{95}$), **Mediana (P50)**, **5°/95° percentile (P05/P95)** e **CDF empirica** completa (`delay_cdf_comparison.png`).
5. **Jain's Fairness Index ($J$):** Misura quanto equamente i pacchetti sono distribuiti tra gli $N$ nodi ($J = 1.0$ significa equità perfetta; $J = 1/N$ significa che un solo nodo monopolizza il canale):
   $$J(x) = \frac{\left(\sum_{i=1}^N x_i\right)^2}{N \sum_{i=1}^N x_i^2}$$
6. **Metriche Specifiche RL (`scripts/rl_metrics.py` e `scripts/experiments.py`):** Tempo di convergenza del throughput ($t^* = 15$ episodi, prima misura della media mobile MA(15)), costo di esplorazione ($\varepsilon$-decreasing vs. $\varepsilon$ fisso su 30 seed), convergenza comportamentale vs. numerica, ablazione su $\gamma$, adattamento non-stazionario ($N: 5 \to 25 \to 10$), memoria occupata (`19.02 KB`), latenza di inferenza CPU (`66.1 us`/stazione) e overhead di segnalazione (`0 bytes`).
* **Nota sull'energia:** consumi e network lifetime sono volutamente fuori scope — il simulatore astrae il PHY radio e il focus è sull'efficienza MAC sotto traffico saturo. L'overhead del controllo RL è invece misurato in memoria (19.02 KB), latenza (66.1 µs) e segnalazione (0 byte).

### Validazione Matematica con il Modello di Bianchi (2000) e *Tiny Case by Hand*
Giuseppe Bianchi (2000) ha formulato il modello matematico esatto (basato su catene di Markov bidimensionali) per calcolare throughput e collisioni di una rete IEEE 802.11 satura. Nel file `src/csma_rl/utils/metrics.py` abbiamo implementato il risolutore numerico delle equazioni di Bianchi con $CW_{\min}=16, CW_{\max}=1024$ ($m=6$):
* Per $N=10$ nodi, il modello teorico di Bianchi per BEB dà **$S = 0.5084$** e **collision rate di evento $22.47\%$** (vicino al **$21.31\% \pm 0.10\%$** empirico e **$S = 0.5017 \pm 0.0006$** su **30 seed**).
* Calcoliamo anche il **limite teorico massimo assoluto ($S^* = 0.5391$ per $N=10$, $\tau^* = 0.0265 \implies CW^* = \frac{2}{\tau^*} - 1 \approx 74.5$, con event collision rate $11.64\%$ e probabilità condizionata $p^* = 21.45\%$)**, che rappresenta il tetto fisico di riferimento.
* In **`tests/test_tiny_case_hand.py`** (parte dei **32/32 unit test** superati) abbiamo inoltre formalizzato una verifica analitica passo-passo su una mini-rete da **$N = 2$ nodi** (*Tiny Case by Hand*): traccia esatta di slot vuoti ($\sigma = 1$), collisioni ($T_c = 26$), congelamento del backoff durante una trasmissione riuscita ($T_s = 30$), calcolo manuale dei reward V4 e verifica algebrica dell'aggiornamento di Bellman.

### Astrazioni consapevoli del simulatore (da conoscere per l'orale)
* **Traffico saturo (*Infinite Backlog*):** Ogni nodo ha sempre un pacchetto pronto in coda.
* **Dominio di collisione unico:** Tutti i nodi si sentono reciprocamente (niente terminali nascosti o esposti).
* **Tempo discretizzato a slot virtuali e DIFS aggregato:** DIFS, SIFS e payload sono aggregati nelle durate $T_s$ e $T_c$ per allineare il passo decisionale all'interfaccia Gymnasium, con backoff campionato in $\{0, 1, \dots, CW - 1\}$ e congelamento del countdown sul canale occupato.

---

## 3. Formalizzazione MDP a 7 Step & Gli Algoritmi Confrontati

### 3.1 La Formalizzazione MDP a 7 Step (Ricetta di Progettazione RL)
Per l'orale è fondamentale presentare il problema secondo lo schema canonico a **7 step** per protocolli di rete controllati da RL:
1. **Control Knob:** Dimensione della Contention Window $CW_i \in \{16, 32, 64, 128\}$ scelta da ciascuna stazione all'inizio di ogni ciclo di contesa ($b \in \{0, \dots, CW_i-1\}$, mantenendo intatto il *carrier sense freezing* fisico).
2. **Agente:** Rete neurale condivisa (**IDQN con Parameter Sharing**; rete V4: $4{,}868$ parametri, $19.02\text{ KB}$, $66.1\,\mu\text{s}$/stazione; V1–V2 usano un'osservazione 2D, $4{,}612$ parametri) eseguita localmente su ogni stazione in modo completamente decentralizzato ($0\text{ byte}$ di segnalazione).
3. **Spazio degli Stati ($\mathcal{S}$):** Vettore locale 6D (`state_dim = 6`) per V3–V4 (V1–V2 usano un'osservazione 2D), formato dallo storico recente del canale $H_5 \in \{0,1\}^5$ e dal contatore di collisioni consecutive $c_{\text{coll}}^i$.
4. **Spazio delle Azioni ($\mathcal{A}$):** 4 azioni discrete $a_t^i \in \{0, 1, 2, 3\} \mapsto CW_i \in \{16, 32, 64, 128\}$.
5. **Funzione di Reward ($R$):** Reward cooperativo / *congestion-aware* di V4 modulato dall'occupazione recente del canale $f_{\text{busy}} = \frac{1}{5}\sum_{k=1}^5 H_{5,k}$:
   * $+5.0 + 2.0\,f_{\text{busy}}$ su trasmissione propria riuscita (`ACK`);
   * $+2.0$ su deferral durante il successo di un altro nodo;
   * $-2.0 - 2.5\,f_{\text{busy}}$ su collisione;
   * $0.0$ su deferral durante collisione altrui;
   * $-0.05$ su slot completamente vuoto.
6. **Algoritmo RL:** Deep Q-Learning off-policy con Experience Replay ($20{,}000$ transizioni), Target Network periodica ed esplorazione $\varepsilon$-decreasing ($1.0 \to 0.05$ in training, $\varepsilon = 0$ in valutazione).
7. **Valutazione:** Benchmark statistici multi-seed ($n=30$ seed con IC al 95%) contro BEB standard ($m=6$), una **baseline statica tarata (`CW=64`)**, 4 Multi-Armed Bandit *stateless* e l'**Oracolo teorico di Bianchi $S^*$**, più il *tiny case* calcolato a mano (`tests/test_tiny_case_hand.py`).

### 3.2 I Livelli Algoritmo Confrontati
I protocolli di apprendimento controllano **esattamente la stessa rete fisica** e scelgono tra 4 azioni discrete:
$$\text{Azione } a \in \{0, 1, 2, 3\} \implies CW \in \{16, 32, 64, 128\}$$
mentre la baseline standard IEEE 802.11 BEB opera sull'intero intervallo standard $CW \in \{16, 32, 64, 128, 256, 512, 1024\}$ ($m = 6$) e la baseline statica ottimizzata fissa $CW = 64$.

#### Livello 1: Protocolli Statici — IEEE 802.11 BEB (`StandardCSMAAgent`) e Regola Statica Tarata (`StaticCWAgent`, `CW=64`)
* **BEB Standard:** Parte da $CW=16$, raddoppia a ogni collisione fino a $1024$ ($m = 6$), torna a $16$ dopo un `ACK`. Non apprende nulla.
* **Regola Statica Tarata (`CW=64`):** Mantiene fissa la finestra $CW=64$ per tutti i nodi. A $N=10$ fisso raggiunge il throughput grezzo più alto ($S = 0.5236 \pm 0.0012$ su 30 seed, con $13.43\% \pm 0.20\%$ collisioni), ma non si adatta dinamicamente se $N$ cambia nel tempo.

#### Livello 2: Adattamento *Stateless* — Multi-Armed Bandits (`mab_agent.py`)
I Multi-Armed Bandit sono una forma di **Action-Value Learning (Q-Learning tabulare a singolo stato, $\vert{}\mathcal{S}\vert{}=1, \gamma=0$)** che **non osserva lo stato del canale** (non ha memoria degli slot passati), ma impara online quale finestra $CW$ rende meglio basandosi sull'esito fisico ricevuto dalla scheda di rete (`ACK` $= +1.0$ vs. `ACK Timeout` $= -1.5$, meno una penalità per il ritardo di attesa) con media scontata ($\gamma_{\text{mab}} = 0.985$). Abbiamo confrontato 4 strategie classiche su **30 seed**:
1. **Pure Greedy ($Q_0 = 0, \epsilon = 0$):** Sceglie sempre la $CW$ con la media storica più alta ($67.3\%$ su $CW=16$, fairness $0.8131 \pm 0.0320$, $S = 0.4461 \pm 0.0112$, collisioni $32.30\% \pm 2.09\%$).
2. **Constant $\epsilon$-Greedy ($\epsilon = 0.10$):** Nel $90\%$ dei casi sceglie la $CW$ migliore, ma nel $10\%$ prova una finestra a caso ($61.9\% / 24.8\% / 9.1\% / 4.2\%$, fairness $0.9834 \pm 0.0030$, $S = 0.4733 \pm 0.0025$, collisioni $27.19\% \pm 0.51\%$).
3. **Optimistic Initial Values ($Q_0 = +2.0, \epsilon = 0$):** Inizializza tutte le finestre a $+2.0$, portando il sistema a privilegiare finestre piccole ($67.7\%$ su $CW=16$, $S = 0.4505 \pm 0.0116$, collisioni $31.49\% \pm 2.17\%$, fairness $0.8070 \pm 0.0326$).
4. **Discounted UCB1 ($c = 1.4, \gamma_{\text{mab}} = 0.985$):** Aggiunge alla stima media un bonus di incertezza $\sqrt{\ln t / N_t}$ e sconta il passato, distribuendo le scelte ($37.6\% / 28.6\% / 20.7\% / 13.0\%$) e raggiungendo $S = 0.5119 \pm 0.0009$ ($18.30\% \pm 0.19\%$ collisioni, fairness $0.9969 \pm 0.0005$).

#### Livello 3: Deep Q-Learning (`dqn_agent.py`, V1–V4)
Gli agenti **DQN V3–V4** usano una rete neurale (`6 -> 64 -> 64 -> 4`, **$4{,}868$ parametri**, **$19.02\text{ KB}$** in FP32, **$66.1\,\mu\text{s}$**/stazione) con **Parameter Sharing**, **Experience Replay** ($20{,}000$ transizioni) e **Target Network**, con **0 byte** di segnalazione; V1–V2 usano un'osservazione 2D (`2 -> 64 -> 64 -> 4`, **$4{,}612$ parametri**):
* **V1 (Conservative RL):** Reward simmetrico ($+1.0 / -1.0 / 0.0$) che produce una policy conservativa sulle collisioni ($7.32\% \pm 0.13\%$ su 30 seed, $S = 0.5140 \pm 0.0007$, fairness $0.9995 \pm 0.0001$), definendo il vertice di massimo throughput della frontiera di Pareto (`25,70 pkt/1.000 σ` su 30 seed; `25,80 pkt/1.000 σ` e `7.04%` collisioni a `seed=42`) con mediana di accesso di `385.0` slot.
* **V2 (Aggressive RL):** L'incentivo di vittoria non bilanciato ($+10.0$ contro $-1.0$ su collisione) innesca una classica *Tragedy of the Commons* in cui le stazioni scelgono avidamente $CW=16$, portando le collisioni al $33.45\% \pm 0.08\%$ e $S = 0.4407 \pm 0.0005$ su 30 seed (`22,04 pkt/1.000 σ`; `22,14 pkt/1.000 σ` e `33.12%` collisioni a `seed=42`).
* **V3 (RL + History):** Integra lo storico del canale $H_5$ senza la componente cooperativa di V4, mitigando le collisioni rispetto a V2 ($26.02\% \pm 0.11\%$, $S = 0.4782 \pm 0.0007$, fairness $0.9995 \pm 0.0001$ su 30 seed; `23,91 pkt/1.000 σ`; `24,11 pkt/1.000 σ` e `25.41%` collisioni a `seed=42`).
* **V4 (Cooperative MARL & CS Freezing — La Soluzione a Collisioni Minime):** Combina storico del canale $H_5$, reward cooperativo/*congestion-aware* e *DIFS-bounded carrier-sense freezing*, raggiungendo a $N=10$ (30 seed) **$S = 0.5099 \pm 0.0007$** ($94.6\%$ del limite teorico $S^* = 0.5391$), il **tasso di collisioni più basso in assoluto ($6.86\% \pm 0.11\%$, $-67.8\%$ relativo rispetto a BEB)** e **Fairness $0.9995 \pm 0.0001$** (`25,50 pkt/1.000 σ` su 30 seed; `25,56 pkt/1.000 σ` e `6.81%` collisioni a `seed=42`) — convergendo a una $CW=128$ costante in ogni stato.

### Come giustificare all'orale le Learning Curves (`V1`–`V4`), le Scelte e i Limiti Critici
* **Oscillazioni nelle curve (`learning_curves_v*.png`):** Ogni episodio ha variabilità dovuta al backoff casuale e all'esplorazione $\varepsilon$-greedy; la media mobile `MA(15)` aiuta a leggere il trend complessivo.
* **Convergenza comportamentale vs. numerica (`epsilon_and_convergence_analysis.png`):** In IDQN multi-agente gli aggiornamenti simultanei rendono non-stazionario il target di Bellman, quindi la *Bellman MSE Loss* fluttua durante il training mentre la *policy stability* converge rapidamente al **`100.0%` già dall'episodio 50** (rimanendo al `100.0%` agli episodi 150 e 300).
* **Analisi critica e limiti da dichiarare:**
  1. *Non-stazionarietà dell'IDQN in training:* come mostra `rl_metrics.py`, la non-stazionarietà tra agenti simultanei genera varianza nei run di training da zero (`Baseline Config (lr=5e-4, gamma=0.95)` risulta la configurazione più stabile rispetto a learning rate troppo alti o orizzonti miopi in training), mentre ai decision epoch (80 valutazioni appaiate in `experiments.py`: 8 seed di training × 10 seed di valutazione) sia $\gamma = 0.0$ che $\gamma = 0.95$ convergono alla stessa policy greedy indotta — la $CW=128$ costante — ($S = 0.5093$, $6.99\%$ collisioni, identici a 4 decimali; $S = 0.5099 \pm 0.0007$ su 30 seed) perché il bonus cooperativo $+2.0$ incorpora il credito sociale a singolo step direttamente in $R_t$;
  2. *Scalabilità zero-shot e limiti dell'action space ($CW_{\max}=128$):* addestrato esclusivamente a $N=10$, V4 Zero-Shot — la $CW=128$ costante appresa — batte sia BEB che D-UCB1 su tutte le reti dense ($N=20$: $0.5189$ vs $0.4706$; $N=30$: $0.4984$ vs $0.4503$; $N=50$: $0.4381$ vs $0.4221$), comprime la coda P95 del ritardo anche a $N=50$ (`6008.4` vs `10496.8` slot di BEB) e mantiene fairness $\ge 0.9971$, ma evidenzia due limiti strutturali: (i) a basso carico ($N=5$) la $CW=128$ costante tende a deferire eccessivamente ($S = 0.4506$ vs $0.5289$ di BEB); (ii) a carico estremo ($N=50$) il tetto discreto $CW_{\max}=128$ ($m=3$) resta al di sotto dell'ottimo teorico di Bianchi ($CW^* \approx 389$, o $\approx 360$ con la formula approssimata), lasciando le collisioni al $33.22\%$ (pur restando inferiori al $36.49\%$ di BEB).

---

## 4. Architettura del Codice (Come è organizzato il repository)

```text
Self-Optimizing CSMA-CA/
├── main.py                        # Punto d'ingresso unico (Menu interattivo + CLI, 13 step)
├── src/csma_rl/
│   ├── envs/csma_env.py           # Simulatore Gymnasium IEEE 802.11 DCF (fisica MAC/PHY + dynamic N + delay)
│   ├── agents/
│   │   ├── baseline.py            # Protocollo standard IEEE 802.11 BEB (CW 16..1024, m=6)
│   │   ├── mab_agent.py         # I 4 Multi-Armed Bandit (Greedy, Eps-Greedy, Optimistic, UCB1)
│   │   └── dqn_agent.py         # Rete neurale DQN, Experience Replay e Parameter Sharing
│   └── utils/
│       ├── config.py              # Parametri fisici 802.11 (sigma, Ts, Tc, T_payload) e iperparametri
│       ├── metrics.py           # Risolutore analitico di Bianchi (2000), S* e Jain's Fairness
│       ├── stats.py             # Intervalli di confidenza 95%, test non-overlap, quantili/CDF
│       └── plotting.py          # Generazione grafici di Pareto e curve di apprendimento
├── scripts/
│   ├── run_baseline.py            # Esecuzione singola della Baseline BEB
│   ├── train.py                   # Addestramento modelli DQN (V1-V4)
│   ├── evaluate.py                # Tabella comparativa su singolo seed
│   ├── plot_pareto.py             # Grafico del Fronte di Pareto
│   ├── plot_head_to_head.py       # Benchmark statistico su 30 seed + grafici BEB vs. V4 e Delay CDF
│   ├── compare_bandits.py         # Benchmark multi-seed (30 seed) dei 4 Multi-Armed Bandit
│   ├── scalability.py               # Stress-test di scalabilità da 5 a 50 nodi (30 seed, 50.000 eventi decisionali)
│   ├── rl_metrics.py              # Valutazione metriche RL (t*, exploration cost, overhead, sensitività)
│   └── experiments.py             # Esperimenti su 30 seed (gamma/eps, non-stazionario, CW=64 & S*)
├── models/                        # Pesi salvati (.pth) e metadati (.json) addestrati su N=10
├── results/                       # Grafici PNG ad alta risoluzione, metriche JSON (30 seed) e final_run_log.txt
└── tests/                         # Suite completa dei 32 unit test (incl. tiny case a mano)
```

## 5. Risultati Principali e Cosa Dimostrano (n = 30 Seed Indipendenti)

### Scoperta 1: Confronto Statistico su 30 Seed ($N = 10$ nodi, 50.000 eventi decisionali a regime, Mean $\pm$ 95% CI)

Valutando tutti i modelli su 30 seed indipendenti (`42..71`) e applicando il test di non-sovrapposizione degli IC al 95%:

- **Baseline BEB ($m=6$):** $21.31\% \pm 0.10\%$ collisioni (vicino al valore teorico di Bianchi $22.47\%$), Throughput Normalizzato $S = 0.5017 \pm 0.0006$, ritardo medio per-pacchetto $397.4 \pm 0.6$ slot ($\text{P05} = 30.0$, $\text{Mediana} = 157.0$, $\text{P95} = 1213.0$, $\text{CoV} = 3.49$), Fairness $0.9890 \pm 0.0016$.
- **DQN V4 (Cooperativo):** $6.86\% \pm 0.11\%$ collisioni ($-67.8\%$ relativo), Throughput Normalizzato $S = 0.5099 \pm 0.0007$ ($+1.65\%$, pari al $94.6\%$ di $S^*$), ritardo medio $392.2 \pm 0.5$ slot ($-1.3\%$, $\text{P05} = 44.0$, $\text{Mediana} = 376.0$, $\text{P95} = 804.0$, $\text{CoV} = 0.63$), Fairness $0.9995 \pm 0.0001$.

Tutti e quattro gli intervalli di confidenza al 95% di V4 sono completamente disgiunti da quelli di BEB (`DIFFERENT`).

### Scoperta 2: Il confronto tra i 4 Multi-Armed Bandit vs. DQN V4 (30 Seed)

- **Pure Greedy:** $S = 0.4461 \pm 0.0112$, collisioni $32.30\% \pm 2.09\%$, fairness $0.8131 \pm 0.0320$ ($67.3\%$ su $CW=16$).
- **Optimistic Initial Values:** $S = 0.4505 \pm 0.0116$, collisioni $31.49\% \pm 2.17\%$, fairness $0.8070 \pm 0.0326$ ($67.7\%$ su $CW=16$).
- **$\epsilon$-Greedy ($\epsilon=0.10$):** $S = 0.4733 \pm 0.0025$, collisioni $27.19\% \pm 0.51\%$, fairness $0.9834 \pm 0.0030$.
- **Discounted UCB1:** $S = 0.5119 \pm 0.0009$, collisioni $18.30\% \pm 0.19\%$, fairness $0.9969 \pm 0.0005$ ($37.6\% / 28.6\% / 20.7\% / 13.0\%$).
- **DQN V4 (Cooperativo):** $S = 0.5099 \pm 0.0007$, collisioni $6.86\% \pm 0.11\%$, fairness $0.9995 \pm 0.0001$.

### Scoperta 3: Scalabilità Zero-Shot fino a 50 nodi e Limite dell'Action Space (30 Seed, 50.000 eventi decisionali)

| Stazioni ($N$) | Baseline BEB $m=6$ ($S \pm \text{CI}_{95}$ / Coll. %) | Bandit UCB1 ($S \pm \text{CI}_{95}$) | DQN V4 Zero-Shot ($S \pm \text{CI}_{95}$ / Coll. % / Fairness) |
| :---: | :---: | :---: | :---: |
| **5** | **$0.5289 \pm 0.0005$** / $14.80\%$ | $0.5264 \pm 0.0007$ | $0.4506 \pm 0.0008$ / **$3.17\% \pm 0.09\%$** / **0.9996** |
| **10** | $0.5017 \pm 0.0006$ / $21.31\%$ | **$0.5119 \pm 0.0009$** | $0.5099 \pm 0.0007$ / **$6.86\% \pm 0.11\%$** / **0.9995** |
| **20** | $0.4706 \pm 0.0006$ / $27.62\%$ | $0.3966 \pm 0.0012$ | **$0.5189 \pm 0.0006$** / **$14.12\% \pm 0.11\%$** / **0.9989** |
| **30** | $0.4503 \pm 0.0005$ / $31.42\%$ | $0.2905 \pm 0.0008$ | **$0.4984 \pm 0.0006$** / **$20.77\% \pm 0.10\%$** / **0.9984** |
| **50** | $0.4221 \pm 0.0005$ / $36.49\%$ | $0.1733 \pm 0.0005$ | **$0.4381 \pm 0.0005$** / **$33.22\% \pm 0.08\%$** / **0.9971** |

### Scoperta 4: Validazione su 30 Seed — Baseline Statica (`CW=64`), Regime Non-Stazionario ($N: 5 \to 25 \to 10$) e Ablazioni su $\gamma$ ed $\varepsilon$

- **Stazionario $N=10$ (30 seed):** Oracle: Bianchi Optimal $S^*$ ($S = 0.5391$, $11.64\%$ coll.), Static Tuned Rule (`CW=64`) ($S = 0.5236 \pm 0.0012$, $13.43\% \pm 0.20\%$ coll.), Tabular Q-Learning ($224 \times 4$) ($S = 0.5220 \pm 0.0009$, $9.39\% \pm 0.16\%$ coll.), Bandit (Discounted UCB1) ($S = 0.5134 \pm 0.0010$, $18.04\% \pm 0.22\%$ coll.), DQN V4 (Cooperative MARL) ($S = 0.5099 \pm 0.0007$, **$6.87\% \pm 0.12\%$** coll.), Baseline (BEB Standard, $m=6$) ($S = 0.5018 \pm 0.0008$, $21.29\% \pm 0.13\%$ coll.), BEB Capped ($m=3, CW \le 128$) ($S = 0.4888 \pm 0.0007$, $24.05\% \pm 0.10\%$ coll.). Nota: la riga D-UCB1 di questo benchmark non è bit-riproducibile perché il bandit è creato senza seed esplicito (limite noto).
- **Regime non-stazionario ($N: 5 \to 25 \to 10$, 30 seed):** **DQN V4 conquista il 1° posto assoluto con $S = 0.4985 \pm 0.0008$**, superando Standard BEB ($m=6$, $0.4931 \pm 0.0006$), Static Tuned Rule (`CW=64`, $0.4830 \pm 0.0008$) e Stateless Bandit (D-UCB1, $0.4343 \pm 0.0013$) — non adattandosi (la sua azione è la $CW=128$ costante in ogni stato), ma perché quella costante è robusta al variare della densità mentre `CW=64` è tarata solo per $N=10$.
- **Ablazione $\gamma$:** DQN V4 Myopic ($\gamma=0.0$) e DQN V4 Far-Sighted ($\gamma=0.95$) convergono alla stessa identica policy greedy indotta — la $CW=128$ costante — ($S = 0.5093$, $6.99\%$ collisioni, mediana $376.2$ slot, identici a 4 decimali su 80 valutazioni appaiate: 8 seed di training × 10 seed di valutazione) poiché il bonus cooperativo $+2.0$ di V4 incorpora già l'incentivo sociale a singolo step direttamente in $R_t$.
- **Esplorazione $\varepsilon$ (30 seed, stesso checkpoint congelato valutato con $\varepsilon$ iniettato):** $\varepsilon$-Decreasing ($\varepsilon \to 0$) raggiunge $S = 0.5099 \pm 0.0007$ ($6.87\% \pm 0.12\%$ collisioni), mentre l'esplorazione residua $\varepsilon \in \{0.05, 0.10, 0.20\}$ fa crescere monotonicamente le collisioni ($7.03\%$, $7.29\%$, $7.64\%$) aumentando lievemente il throughput ($0.5115$, $0.5125$, $0.5157$) per effetto di occasionali tentativi aggressivi con $CW=16$; portare $\varepsilon \to 0$ elimina quindi le collisioni esplorative a regime.


## 6. Comandi Rapidi per Eseguire Tutto

```bash
# Menu interattivo completo
python main.py

# Esegue tutta la pipeline sperimentale dall'inizio alla fine (13 step)
python main.py --all

# Benchmark statistico su 30 seed per tutti i modelli + grafici BEB vs. V4 e Delay CDF
python main.py --head-to-head

# Confronto multi-seed (30 seed) tra i 4 Multi-Armed Bandit
python main.py --bandits

# Stress-test di scalabilità su 30 seed da 5 a 50 nodi
python main.py --scalability

# Metriche specifiche RL (convergenza t*, exploration cost, overhead, sensitività)
python main.py --rl-metrics

# Esperimenti su 30 seed allineati alla lezione (gamma/eps, non-stazionario, CW=64 & S*)
python main.py --experiments

# Suite completa dei 32 test unitari (incl. tiny case calcolato a mano su 2 nodi)
python main.py --test
```