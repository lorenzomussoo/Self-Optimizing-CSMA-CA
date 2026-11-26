# Self-Optimizing CSMA/CA: Autonomous Contention Window Control via Multi-Armed Bandits and Cooperative Deep MARL

---

## 1. Il Problema: Come funziona il Wi-Fi e perché va in crisi?

Quando più dispositivi (smartphone, laptop, sensori IoT) sono collegati allo stesso Access Point Wi-Fi, condividono **un unico canale radio**. Se due dispositivi trasmettono nello stesso istante, i loro segnali radio si sovrappongono e si distruggono a vicenda: si verifica una **collisione**, ed entrambi i pacchetti vanno ritrasmessi.

Per evitare questo caos senza avere un "vigile" centrale che assegna i turni a ogni microsecondo, lo standard **IEEE 802.11 (Wi-Fi)** utilizza una modalità distribuita chiamata **DCF (Distributed Coordination Function)** basata sul protocollo **CSMA/CA** (*Carrier Sense Multiple Access with Collision Avoidance*).

### Come funziona il meccanismo standard (BEB — Binary Exponential Backoff)
1. **Ascolto del canale (*Carrier Sense*):** Prima di trasmettere, ogni nodo ascolta il mezzo radio per un breve intervallo di guardia chiamato **DIFS**.
2. **Estrazione del timer di attesa (*Backoff*):** Se il canale è libero, il nodo non trasmette subito (altrimenti tutti i nodi in attesa trasmetterebbero contemporaneamente appena il canale si libera!), ma sceglie un numero intero casuale $b$ compreso tra $1$ e una **Contention Window ($CW$)**:
   $$b \in \{1, 2, \dots, CW\}$$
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
* **Perché escludiamo *Measurement* su hardware reale:** (1) *Controllabilità e Fattibilità*: modificare $CW$ slot-by-slot richiede patch al firmware Wi-Fi/mac80211 e non permette di isolare fino a 50 stazioni sature senza interferenze esterne; (2) *Ripetibilità*: la simulazione consente di testare tutti gli algoritmi sugli stessi identici 20 e 30 seed casuali (`42..71`).
* **Perché usiamo entrambe *Analytical* e *Simulation*:** Il modello analitico di **Bianchi (2000)** valida la fisica del simulatore e fissa il tetto teorico massimo $S^*$, ma è trattabile in forma chiusa solo per protocolli stazionari memoryless (BEB); quando $CW$ dipende dallo storico non-Markoviano del canale ($H_5$) e dall'apprendimento simultaneo di $N$ agenti, la simulazione discreta diventa indispensabile.

### Tempi fisici normalizzati ($\sigma = 1$)
Per rendere i risultati scientificamente validi, il simulatore (`src/csma_rl/envs/csma_env.py`) riproduce le asimmetrie temporali reali dell'IEEE 802.11 DCF:
* **Slot vuoto ($\sigma = 1.0$):** Se nessuno trasmette, passa solo un breve slot di silenzio (es. $9\,\mu\text{s}$ in 802.11a/g). Costa pochissimo tempo.
* **Trasmissione riuscita ($T_s = 30.0\,\sigma$):** Occupa il canale per $\text{DIFS} + \text{Header} + \text{Payload} + \text{SIFS} + \text{ACK}$. Di questi 30 slot, **$T_{\text{payload}} = 20.0\,\sigma$** sono dati utili effettivi.
* **Collisione ($T_c = 26.0\,\sigma$):** Occupa il canale per $\text{DIFS} + \text{Header} + \text{Payload} + \text{ACK Timeout}$. Brucia quasi lo stesso tempo di una trasmissione riuscita, ma **produce zero dati utili**.

### Metriche Misurate (Non-redundancy, Completeness, Low variability)
1. **Throughput totale (Pacchetti):** Numero complessivo di pacchetti consegnati con successo a regime.
2. **Collision Rate (%):** Percentuale di tentativi di trasmissione finiti in collisione:
   $$\text{Collision Rate} = \frac{N_{\text{collisioni}}}{N_{\text{successi}} + N_{\text{collisioni}}} \times 100$$
3. **Normalized Airtime Throughput ($S$):** La metrica più importante nelle reti wireless. Indica la frazione di tempo fisico totale speso a inviare **dati utili** (misura l'efficienza fisica del canale):
   $$S = \frac{N_{\text{successi}} \times T_{\text{payload}}}{T_{\text{totale trascorso}}}$$
4. **Packet MAC Access Delay ($D_k$ — Mean, Median P50, P95, CoV, CDF):** Tempo trascorso dal singolo pacchetto dal momento in cui arriva in testa alla coda fino alla ricezione dell'ACK. Poiché la distribuzione dei ritardi MAC è fortemente asimmetrica (*right-skewed*, con Coefficient of Variation $\text{CoV} = \sigma / \mu > 1$), riportiamo sia la media ($\text{Mean} \pm \text{CI}_{95}$) sia la **Mediana (P50)**, il **95° percentile (P95)** e la **CDF empirica** completa (`delay_cdf_comparison.png`).
5. **Jain's Fairness Index ($J$):** Misura quanto equamente i pacchetti sono distribuiti tra gli $N$ nodi ($J = 1.0$ significa equità perfetta; $J = 1/N$ significa che un solo nodo monopolizza il canale):
   $$J(x) = \frac{\left(\sum_{i=1}^N x_i\right)^2}{N \sum_{i=1}^N x_i^2}$$
6. **Metriche Specifiche RL (`scripts/rl_metrics.py` e `scripts/experiments.py`):** Tempo di convergenza $t^*$ (episodio in cui il modello entra nella banda del $2\%$ asintotico), costo di esplorazione ($\varepsilon$-decreasing vs. $\varepsilon$ fisso su 30 seed), convergenza comportamentale vs. numerica, ablazione miope ($\gamma = 0.0$) vs. lungimirante ($\gamma = 0.95$), adattamento non-stazionario ($N: 5 \to 25 \to 10$), memoria occupata (`19.02 KB`), latenza di inferenza CPU (`55.48 us`/stazione) e overhead di segnalazione (`0 bytes`).

### Validazione Matematica con il Modello di Bianchi (2000) e *Tiny Case by Hand*
Giuseppe Bianchi (2000) ha formulato il modello matematico esatto (basato su catene di Markov bidimensionali) per calcolare throughput e collisioni di una rete IEEE 802.11 satura. Nel file `src/csma_rl/utils/metrics.py` abbiamo implementato il risolutore numerico delle equazioni di Bianchi con $CW_{\min}=16, CW_{\max}=1024$ ($m=6$):
* Confrontando il nostro simulatore standard con le formule teoriche di Bianchi su 10 nodi a regime (media su **20 seed**), otteniamo **$22.34\% \pm 0.14\%$ di collisioni empiriche contro il $22.47\%$ teorico** (scarto **$0.13\%$**). Questo certifica che la fisica del simulatore è fedele allo standard.
* Calcoliamo anche il **limite teorico massimo assoluto ($S^* = 0.5391$ per $N=10$, $\tau^* = 0.0265 \implies CW^* = \frac{2}{\tau^*} - 1 \approx 74.5$, con event collision rate $11.64\%$ e probabilità condizionata $p^* = 21.46\%$)**, che rappresenta il tetto fisico oltre il quale nessun protocollo ad accesso casuale slotted può andare.
* In **`tests/test_tiny_case_hand.py`** abbiamo inoltre formalizzato una verifica analitica passo-passo su una mini-rete da **$N = 2$ nodi** (*Tiny Case by Hand*): traccia esatta di slot vuoti ($\sigma = 1$), collisioni ($T_c = 26$), congelamento del backoff durante una trasmissione riuscita ($T_s = 30$), calcolo manuale dei reward cooperativi V4 ($+5.0 / +2.0 / -2.0 / -0.05$) e verifica algebrica dell'aggiornamento di Bellman.

### Astrazioni consapevoli del simulatore (da conoscere per l'orale)
* **Traffico saturo (*Infinite Backlog*):** Ogni nodo ha sempre un pacchetto pronto in coda.
* **Dominio di collisione unico:** Tutti i nodi si sentono reciprocamente (niente terminali nascosti o esposti).
* **Warm-up transiente scartato:** I primi `1.000` virtual slot di ogni valutazione vengono scartati prima di raccogliere throughput, collisioni e ritardi, così da misurare esclusivamente il regime stazionario.
* **Tempo discretizzato a slot virtuali e DIFS aggregato:** DIFS, SIFS e payload sono aggregati nelle durate $T_s$ e $T_c$ per allineare il passo decisionale all'interfaccia Gymnasium, con backoff campionato in $[1, CW]$.

---

## 3. Formalizzazione MDP a 7 Step & Gli Algoritmi Confrontati

### 3.1 La Formalizzazione MDP a 7 Step (Ricetta di Progettazione RL)
Per l'orale è fondamentale presentare il problema secondo lo schema canonico a **7 step** per protocolli di rete controllati da RL:
1. **Control Knob:** Dimensione della Contention Window $CW_i \in \{16, 32, 64, 128\}$ scelta da ciascuna stazione all'inizio di ogni ciclo di contesa (mantenendo intatto il *carrier sense freezing* fisico).
2. **Agente:** Rete neurale condivisa (**IDQN con Parameter Sharing**, $4{,}868$ parametri, $19.02\text{ KB}$) eseguita localmente su ogni stazione in modo completamente decentralizzato ($0\text{ byte}$ di segnalazione).
3. **Spazio degli Stati ($\mathcal{S}$):** Vettore locale 6D $o_t^i = [h_{t-4}, h_{t-3}, h_{t-2}, h_{t-1}, h_t, c_{\text{coll}}^i]$, formato dallo storico binario degli ultimi 5 slot del canale $H_5 \in \{0,1\}^5$ più il contatore di collisioni consecutive $c_{\text{coll}}^i$.
4. **Spazio delle Azioni ($\mathcal{A}$):** 4 azioni discrete $a_t^i \in \{0, 1, 2, 3\} \mapsto CW_i \in \{16, 32, 64, 128\}$.
5. **Funzione di Reward ($R$):** Reward cooperativo (*Social Welfare*) di V4: $+5.0$ (successo proprio), $+2.0$ (attesa educata durante il successo di un altro nodo), $-2.0$ (collisione), $0.0$ (attesa durante collisione), $-0.05$ (canale completamente vuoto).
6. **Algoritmo RL:** Deep Q-Learning off-policy con Experience Replay ($20{,}000$ transizioni), Target Network periodica ed esplorazione $\varepsilon$-decreasing ($1.0 \to 0.05$ in training, $\varepsilon = 0$ in valutazione).
7. **Valutazione:** Benchmark statistici multi-seed ($n=20$ e $n=30$ seed con IC al 95%) contro BEB standard ($m=6$), una **baseline statica tarata ad hoc (`CW=64`)**, 4 Multi-Armed Bandit *stateless* e l'**Oracolo teorico di Bianchi $S^*$**.

### 3.2 I Livelli Algoritmo Confrontati
I protocolli di apprendimento controllano **esattamente la stessa rete fisica** e scelgono tra 4 azioni discrete:
$$\text{Azione } a \in \{0, 1, 2, 3\} \implies CW \in \{16, 32, 64, 128\}$$
mentre la baseline standard IEEE 802.11 BEB opera sull'intero intervallo standard $CW \in \{16, 32, 64, 128, 256, 512, 1024\}$ ($m = 6$) e la baseline statica ottimizzata fissa $CW = 64$ (la potenza di 2 più vicina al valore ottimo teorico $CW^* \approx 74.5$ per $N=10$).

#### Livello 1: Protocolli Statici — IEEE 802.11 BEB (`StandardCSMAAgent`) e Regola Statica Tarata (`StaticCWAgent`, `CW=64`)
* **BEB Standard:** Parte da $CW=16$, raddoppia a ogni collisione fino a $1024$ ($m = 6$), torna a $16$ dopo un `ACK`. Non apprende nulla.
* **Regola Statica Tarata (`CW=64`):** Mantiene fissa la finestra $CW=64$ per tutti i nodi. A $N=10$ fisso e noto a priori è quasi ottima ($S = 0.5213$), ma non sa adattarsi se $N$ cambia nel tempo.

#### Livello 2: Adattamento *Stateless* — Multi-Armed Bandits (`mab_agent.py`)
I Multi-Armed Bandit sono una forma di **Action-Value Learning (Q-Learning tabulare a singolo stato, $\vert{}\mathcal{S}\vert{}=1, \gamma=0$)** che **non osserva lo stato del canale** (non ha memoria degli slot passati), ma impara online quale finestra $CW$ rende meglio basandosi esclusivamente sull'esito fisico ricevuto dalla scheda di rete (`ACK` $= +1.0$ vs. `ACK Timeout` $= -1.5$, meno una piccola penalità per il ritardo di attesa) con media scontata ($\gamma_{\text{mab}} = 0.985$). Abbiamo confrontato 4 strategie classiche:
1. **Pure Greedy ($Q_0 = 0, \epsilon = 0$):** Sceglie sempre la $CW$ con la media storica più alta. *Difetto:* appena un nodo vince una trasmissione con $CW=16$, si blocca su quella scelta monopolizzando il canale (*channel capture*), mentre gli altri nodi restano bloccati su finestre grandi (fairness crolla a $0.7682$).
2. **Constant $\epsilon$-Greedy ($\epsilon = 0.10$):** Nel $90\%$ dei casi sceglie la $CW$ migliore, ma nel $10\%$ prova una finestra a caso. Questa esplorazione continua impedisce il blocco asimmetrico del Greedy puro.
3. **Optimistic Initial Values ($Q_0 = +2.0, \epsilon = 0$):** Inizializza tutte le finestre a un valore ottimistico ($+2.0$, superiore al reward massimo $+1.0$), costringendo i nodi a provarle tutte all'inizio prima di diventare greedy.
4. **Discounted UCB1 ($c = 1.4, \gamma_{\text{mab}} = 0.985$):** Aggiunge alla stima media un bonus di incertezza $\sqrt{\ln t / N_t}$, esplorando le finestre usate meno di recente e dimenticando gradualmente il passato remoto per adattarsi agli altri nodi.

#### Livello 3: Adattamento *Context-Aware* — Deep Q-Learning (`dqn_agent.py`, V1–V4)
A differenza dei Bandit, gli agenti **DQN** estendono il Q-Learning a stati continui/vettoriali usando una rete neurale (`6 -> 64 -> 64 -> 4`, **$4{,}868$ parametri**, **$19.02\text{ KB}$** in FP32) che osserva lo **stato locale del canale** prima di scegliere la $CW$, addestrata con **Experience Replay** ($20{,}000$ transizioni) e **Target Network**. Tutti gli $N$ nodi condividono gli stessi pesi della rete neurale (*Parameter Sharing*), ma prendono decisioni in modo **completamente decentralizzato** ($55.48\,\mu\text{s}$/stazione, **0 byte** di segnalazione). Documentiamo quattro iterazioni progettuali:

* **V1 (Conservative RL):** Stato 2D `[canale_occupato, collisioni_consecutive]`. Reward: $+1$ successo, $-1$ collisione. *Risultato:* i nodi diventano iper-prudenti e scelgono quasi sempre $CW=128$. Le collisioni crollano al $6.87\%$, ma i pacchetti inviati si dimezzano ($\approx 5{,}885$ contro $11{,}570$ di BEB) lasciando il canale vuoto per circa l'$87\%$ degli slot virtuali ($\approx 19\%$ del tempo fisico); sul throughput normalizzato $S$ ($0.5091$) V1 è alto proprio grazie all'assenza quasi totale di collisioni, ma viene scartato per l'elevata latenza mediana di accesso ($373.0$ slot contro $185.0$ di V4).
* **V2 (Aggressive Reward Shaping):** Stesso stato 2D, ma reward $+10$ sul successo e $-0.1$ per ogni slot di attesa. *Risultato:* **Tragedia dei Beni Comuni**. Tutti i nodi scelgono sempre $CW=16$ per non pagare l'attesa, facendo esplodere le collisioni al **$46.48\%$**.
* **V3 (Channel History State):** Lo stato diventa 6D aggiungendo una finestra mobile degli **ultimi 5 slot del canale** ($H_5$) più le collisioni consecutive. I nodi ora "vedono" quanto è trafficato il canale, ma avendo ancora un reward egoistico ($+5$ successo, $-2$ collisione) si sincronizzano dopo gli slot liberi ($31.61\%$ collisioni).
* **V4 (Cooperative MARL & Real CSMA Physics — La Soluzione Ottimale):** Combina lo stato 6D con storico del canale ($H_5$) e una **ricompensa cooperativa (*Social Welfare*)**:
  * $+5.0$ al nodo che trasmette con successo;
  * **$+2.0$ ai nodi in attesa che hanno ceduto il passo senza interferire** durante una trasmissione riuscita;
  * $-2.0$ ai nodi che collidono;
  * $0.0$ ai nodi in attesa durante una collisione;
  * $-0.05$ se il canale resta completamente vuoto.

### Come giustificare all'orale le Learning Curves (`V1`–`V4`), le Scelte e i Limiti Critici
* **Perché nelle curve (`learning_curves_v*.png`) ci sono oscillazioni ogni episodio?** Ogni episodio dura `1.000` virtual slot ($\approx 180\text{--}230$ pacchetti) con backoff casuali e 10 agenti che esplorano contemporaneamente ($\epsilon$-greedy); il vero trend va letto sulla linea scura della media mobile `MA(15)`.
* **V4 (punto chiave per la professoressa):** il throughput `MA(15)` cresce regolarmente da $\approx 188$ a $\approx 225$ pacchetti/episodio (entrando nella banda di convergenza già all'episodio **$t^* = 15$**, quindi i $300$ episodi sono $20\times$ la convergenza). Le collisioni in training restano intorno al $\approx 28\%$ **solo perché resta attiva l'esplorazione casuale $\epsilon_{\min} = 0.05$** (su 10 nodi, a ogni slot c'è il $1 - 0.95^{10} \approx 40.1\%$ di probabilità che almeno un nodo esplori a caso); quando in valutazione spegniamo $\epsilon = 0$, le collisioni scendono subito al **$20.17\% \pm 0.14\%$**.
* **Convergenza Comportamentale vs. Convergenza Numerica (`epsilon_and_convergence_analysis.png`):** In IDQN multi-agente i 10 nodi aggiornano contemporaneamente le loro reti, rendendo non-stazionario il target di Bellman $r + \gamma \max_{a'} Q(s', a')$: per questo la *Bellman MSE Loss* può derivare numericamente anche quando le **policy greedy comportamentali** si sono già stabilizzate su equilibri simmetrici equivalenti.
* **Analisi critica e limiti da dichiarare:**
  1. *Non-stazionarietà dell'IDQN in training:* come mostra l'analisi esplorativa su $3$ seed (`rl_metrics.py`), learning rate alti (`1e-3`) o $\gamma=0.99$ aumentano la varianza tra run di training, mentre `lr=1e-4` ($S=0.5056$) o l'aggiornamento miope ($\gamma = 0.0$, $S=0.5170$) sulle sole epoche di decisione attiva stabilizzano l'apprendimento;
  2. *Limite dell'action space discreto a $CW_{\max}=128$ ($m=3$) contro BEB ($m=6, CW_{\max}=1024$):* nello stress-test Zero-Shot fino a $N=50$, V4 batte il BEB a $N=5$ e $N=10$ e domina sempre il Bandit D-UCB1 ($0.3565$ vs. $0.2365$ a $N=50$), ma per $N \ge 20$ resta sotto al BEB completo a $CW_{\max}=1024$ ($0.3565$ vs. $0.4095$ a $N=50$) proprio perché la rete neurale non ha azioni $> 128$ (quando con $N=50$ la finestra ottimale teorica sarebbe $\approx 350$), pur mantenendo una fairness nettamente superiore ($0.9958$ vs. $0.9512$ del BEB).

---

## 4. Architettura del Codice (Come è organizzato il repository)

```text
Self-Optimizing CSMA-CA/
├── main.py                        # Punto d'ingresso unico (Menu interattivo + CLI)
├── src/csma_rl/
│   ├── envs/csma_env.py           # Simulatore Gymnasium IEEE 802.11 DCF (fisica MAC/PHY + dynamic N + delay)
│   ├── agents/
│   │   ├── baseline.py            # Protocollo standard IEEE 802.11 BEB (CW 16..1024, m=6)
│   │   ├── mab_agent.py         # I 4 Multi-Armed Bandit (Greedy, Eps-Greedy, Optimistic, UCB1)
│   │   └── dqn_agent.py           # Rete neurale DQN, Experience Replay e Parameter Sharing
│   └── utils/
│       ├── config.py              # Parametri fisici 802.11 (sigma, Ts, Tc, T_payload) e iperparametri
│       ├── metrics.py           # Risolutore analitico di Bianchi (2000), S* e Jain's Fairness
│       ├── stats.py               # Intervalli di confidenza 95%, test non-overlap, quantili/CDF
│       └── plotting.py            # Generazione grafici di Pareto e curve di apprendimento
├── scripts/
│   ├── run_baseline.py            # Esecuzione singola della Baseline BEB
│   ├── train.py                   # Addestramento modelli DQN (V1-V4)
│   ├── evaluate.py                # Tabella comparativa su singolo seed
│   ├── plot_pareto.py             # Grafico del Fronte di Pareto
│   ├── plot_head_to_head.py       # Benchmark statistico su 20 seed + grafici BEB vs. V4 e Delay CDF
│   ├── compare_bandits.py         # Benchmark multi-seed (20 seed) dei 4 Multi-Armed Bandit
│   ├── scalability.py             # Stress-test di scalabilità da 5 a 50 nodi (20 seed, 50.000 slot)
│   ├── rl_metrics.py              # Valutazione metriche RL (t*, exploration cost, overhead, sensitività)
│   └── experiments.py             # Esperimenti su 30 seed (gamma/eps, regime non-stazionario, CW=64 & S*)
├── models/                        # Pesi salvati (.pth) e metadati (.json) addestrati su N=10
├── results/                       # Grafici PNG ad alta risoluzione e metriche JSON (20 & 30 seed)
└── tests/                         # Suite completa dei test unitari (20 test incl. tiny case a mano)
```

---

## 5. Risultati Principali e Cosa Dimostrano ($n = 20$ e $n = 30$ Seed Indipendenti)

### Scoperta 1: Confronto Statistico su 20 Seed ($N = 10$ nodi, 50.000 slot a regime, Mean $\pm$ 95% CI)
Valutando tutti i modelli su **20 seed indipendenti** (`42..61`, dopo warm-up di `1.000` slot) e applicando il **test di non-sovrapposizione degli IC al 95%**:
* **Baseline BEB ($m=6$):** $22.34\% \pm 0.14\%$ collisioni (scarto **$0.13\%$** dal valore teorico di Bianchi $22.47\%$), Throughput Normalizzato **$S = 0.4931 \pm 0.0007$**, ritardo medio per-pacchetto $404.0 \pm 1.0$ slot (Mediana $= 200.0$, P95 $= 1218.0$), Fairness $0.9899 \pm 0.0031$.
* **DQN V4 (Cooperativo):** **$20.17\% \pm 0.14\%$ collisioni** (**$-9.7\%$ relativo**), Throughput Normalizzato **$S = 0.5020 \pm 0.0008$** (**$+1.8\%$**), ritardo medio **$398.0 \pm 0.6$ slot** (**$-1.5\%$**, con **Mediana $= 185.0$ slot**, **$-7.5\%$**), Fairness **$0.9983 \pm 0.0004$**.

Tutti e quattro gli intervalli di confidenza al 95% di V4 sono **completamente disgiunti** da quelli di BEB (`DIFFERENT`).

### Scoperta 2: Il confronto tra i 4 Multi-Armed Bandit (*Stateless*, 20 Seed)
Testando i 4 Bandit su 20 seed indipendenti a $N = 10$ nodi emerge chiaramente il ruolo dell'esplorazione in ambienti multi-agente non stazionari:
* **Pure Greedy:** Fairness crolla a **$0.7682$** per effetto della cattura del canale ($57.5\%$ su $CW=16$).
* **Optimistic Initial Values:** Converge sulle finestre piccole ($58.5\%$ su $CW=16$), causando **$29.54\% \pm 2.30\%$** di collisioni.
* **$\epsilon$-Greedy ($\epsilon=0.10$):** Ristabilisce l'equità ($0.9730$) e batte il BEB ($S = 0.4981 \pm 0.0032$).
* **Discounted UCB1:** Distribuisce le scelte su tutte e 4 le finestre ($31.2\% / 27.4\% / 23.9\% / 17.4\%$) e raggiunge **$S = 0.5138 \pm 0.0008$** a densità fissa $N=10$.

### Scoperta 3: Scalabilità *Zero-Shot* fino a 50 nodi e Limite dell'Action Space (20 Seed, 50.000 slot)
Prendendo il modello **DQN V4 addestrato solo su 10 nodi** ($CW \in [16, 128]$) e testandolo senza alcun riaddestramento su reti da **5, 10, 20, 30 e 50 stazioni**:

| Stazioni ($N$) | Baseline BEB $m=6$ ($S \pm \text{CI}_{95}$ / Coll. %) | Bandit UCB1 ($S \pm \text{CI}_{95}$ / Coll. %) | **DQN V4 Zero-Shot ($S \pm \text{CI}_{95}$ / Coll. %)** |
| :---: | :---: | :---: | :---: |
| **5** | $0.5226 \pm 0.0007$ / $15.22\%$ | $0.5189 \pm 0.0009$ / $6.85\%$ | **$0.5296 \pm 0.0009$ / $12.62\%$** |
| **10** | $0.4931 \pm 0.0007$ / $22.34\%$ | **$0.5138 \pm 0.0008$ / $16.71\%$** | **$0.5020 \pm 0.0008$ / $20.17\%$** |
| **20** | **$0.4603 \pm 0.0007$ / $29.05\%$** | $0.4340 \pm 0.0011$ / $33.97\%$ | $0.4562 \pm 0.0012$ / $29.74\%$ |
| **30** | **$0.4392 \pm 0.0006$ / $33.03\%$** | $0.3534 \pm 0.0015$ / $47.88\%$ | $0.4197 \pm 0.0011$ / $36.49\%$ |
| **50** | **$0.4095 \pm 0.0008$ / $38.33\%$** | $0.2365 \pm 0.0013$ / $66.27\%$ | $0.3565 \pm 0.0012$ / $47.33\%$ |

* **Perché i Bandit crollano a $N=30$ e $N=50$ ($66.27\%$ collisioni, $S=0.2365$)?** Perché sono *stateless*: non vedono lo stato istantaneo del canale e continuano a esplorare finestre piccole anche quando la rete è satura.
* **Perché DQN V4 batte sempre UCB1 a $N \ge 20$ ($+50.7\%$ a $N=50$), ma resta sotto al BEB completo ($m=6$)?** Grazie allo storico $H_5$, V4 riconosce la congestione senza conoscere $N$ e seleziona la sua finestra massima ($CW=128$), ma essendo stato addestrato a $N=10$ con spazio azioni cappato a $CW_{\max}=128$ ($m=3$), non può spingersi fino a $CW=1024$ come il BEB standard ($m=6$). In compenso, evita la cattura del canale dei raddoppi fino a $1024$, mantenendo fairness **$0.9958$ contro $0.9512$ del BEB**.

### Scoperta 4: Validazione su 30 Seed — Baseline Statica (`CW=64`), Regime Non-Stazionario ($N: 5 \to 25 \to 10$) e Ablazioni su $\gamma$ ed $\varepsilon$
Gli esperimenti dedicati in `scripts/experiments.py` (`seeds 42..71`, 95% CI) rispondono direttamente alla domanda chiave della lezione: **quando conviene davvero usare il Reinforcement Learning?**

| Protocollo / Policy | Stazionario $N=10$ ($S \pm \text{CI}_{95}$) | Collisioni Staz. $N=10$ | Non-Stazionario ($5 \to 25 \to 10$) $S$ |
| :--- | :---: | :---: | :---: |
| **Oracolo: Limite Teorico Bianchi ($S^*$)** | `0.5391 ± 0.0000` | `11.64% ± 0.00%` | — |
| **Regola Statica Tarata (`CW=64`)** | **`0.5213 ± 0.0009`** | **`13.50% ± 0.15%`** | `0.4798 ± 0.0006` |
| **Baseline BEB Standard ($m=6$)** | `0.4929 ± 0.0007` | `22.39% ± 0.12%` | **`0.4842 ± 0.0005`** |
| **Bandit Stateless (D-UCB1)** | `0.5133 ± 0.0008` | `16.83% ± 0.17%` | `0.4596 ± 0.0009` |
| **DQN V4 (Context-Aware MARL)** | `0.5027 ± 0.0010` | `20.04% ± 0.18%` | **`0.4836 ± 0.0010`** |

* **Regime stazionario vs. non-stazionario:** Se $N=10$ è fisso e noto a priori, una regola statica ben tarata (`CW=64`) raggiunge $S = 0.5213$ ($96.7\%$ dell'oracolo $S^*$). Ma appena il traffico diventa **non-stazionario** ($N: 5 \to 25 \to 10$, `results/non_stationary_adaptation.png`), `CW=64` scende a **$0.4798 \pm 0.0006$** e il Bandit *stateless* D-UCB1 crolla a **$0.4596 \pm 0.0009$**, mentre **DQN V4** risale a **$0.4836 \pm 0.0010$** adattandosi istantaneamente tramite $H_5$ senza conoscere $N$.
* **Ablazione $\gamma = 0.0$ vs. $\gamma = 0.95$ sulle epoche di decisione attiva:** Allenando DQN V4 esclusivamente negli slot in cui il nodo prende effettivamente una decisione MAC (`tx_outcomes != 0`), l'agente miope ($\gamma = 0.0$, equivalente a un *Contextual Bandit* sullo storico $H_5$) raggiunge **$S = 0.5170 \pm 0.0030$** ($9.19\% \pm 2.05\%$ collisioni) contro **$S = 0.5123 \pm 0.0096$** ($11.32\% \pm 4.82\%$ collisioni) di $\gamma = 0.95$, perché elimina la varianza del bootstrapping multi-agente mantenendo intatto il contesto $H_5$.
* **Effetto dell'esplorazione residua ($\varepsilon$):** Mantenere un piccolo rumore stocastico ($\varepsilon = 0.20$) riduce leggermente le collisioni dal $20.04\%$ al **$19.11\%$** ($S = 0.5061 \pm 0.0012$), agendo come regolarizzatore anti-sincronizzazione tra nodi simmetrici.

---

## 6. Comandi Rapidi per Eseguire Tutto

```bash
# Menu interattivo completo
python main.py

# Esegue tutta la pipeline sperimentale dall'inizio alla fine (13 step)
python main.py --all

# Benchmark statistico su 20 seed per tutti i modelli + grafici BEB vs. V4 e Delay CDF
python main.py --head-to-head

# Confronto multi-seed (20 seed) tra i 4 Multi-Armed Bandit
python main.py --bandits

# Stress-test di scalabilità su 20 seed da 5 a 50 nodi
python main.py --scalability

# Metriche specifiche RL (convergenza t*, exploration cost, overhead, sensitività)
python main.py --rl-metrics

# Esperimenti su 30 seed allineati alla lezione (gamma/eps, non-stazionario, CW=64 & Bianchi S*)
python main.py --experiments

# Suite completa dei test unitari (20 test incl. tiny case calcolato a mano su 2 nodi)
python main.py --test
```
