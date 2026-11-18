# Guida Completa al Progetto: Ottimizzazione Autonoma del Protocollo Wi-Fi (CSMA/CA) tramite Multi-Armed Bandits e Deep Reinforcement Learning

**Corso:** Autonomous Networking — Laurea Magistrale in Informatica  
**Università:** Sapienza Università di Roma (A.A. 2026/2027)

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
   * **Collisione:** Se due o più nodi raggiungono $b = 0$ nello stesso istante, non arriva alcun **ACK** (*ACK Timeout*). Entrambi i nodi raddoppiano la propria finestra per ridurre la probabilità di scontrarsi di nuovo: $CW \leftarrow \min(2 \cdot CW, 128)$.

### Perché lo standard BEB ha dei limiti?
Il meccanismo BEB è **rigido, deterministico e privo di memoria**:
* **Reset miope:** Dopo un solo pacchetto andato a buon fine, il nodo riporta subito $CW = 16$, anche se ci sono 30 o 50 dispositivi in rete che stanno lottando per trasmettere. Questo provoca una raffica continua di collisioni.
* **Nessuna percezione della congestione:** Il nodo non osserva quanto spesso il canale è occupato; reagisce solo alle proprie collisioni individuali.

**L'idea centrale del progetto:** Mantenere intatte tutte le regole fisiche del protocollo CSMA/CA (ascolto del canale, congelamento del timer, gestione delle collisioni), ma sostituire la regola fissa con cui il nodo sceglie la dimensione della $CW \in \{16, 32, 64, 128\}$ usando **agenti intelligenti decentralizzati**.

---

## 2. Come è modellata la Fisica del Canale (Rigore vs. Astrazioni)

Per rendere i risultati scientificamente validi, il simulatore (`src/csma_rl/envs/csma_env.py`) riproduce le asimmetrie temporali reali dell'IEEE 802.11 DCF:

### Tempi fisici normalizzati ($\sigma = 1$)
Nel Wi-Fi reale, gli eventi non durano tutti lo stesso tempo:
* **Slot vuoto ($\sigma = 1.0$):** Se nessuno trasmette, passa solo un breve slot di silenzio (es. $9\,\mu\text{s}$ in 802.11a/g). Costa pochissimo tempo.
* **Trasmissione riuscita ($T_s = 30.0\,\sigma$):** Occupa il canale per $\text{DIFS} + \text{Header} + \text{Payload} + \text{SIFS} + \text{ACK}$. Di questi 30 slot, **$T_{\text{payload}} = 20.0\,\sigma$** sono dati utili effettivi.
* **Collisione ($T_c = 26.0\,\sigma$):** Occupa il canale per $\text{DIFS} + \text{Header} + \text{Payload} + \text{ACK Timeout}$. Brucia quasi lo stesso tempo di una trasmissione riuscita, ma **produce zero dati utili**.

### Le 5 metriche misurate
1. **Throughput totale (Pacchetti):** Numero complessivo di pacchetti consegnati con successo.
2. **Collision Rate (%):** Percentuale di tentativi di trasmissione finiti in collisione:
   $$\text{Collision Rate} = \frac{N_{\text{collisioni}}}{N_{\text{successi}} + N_{\text{collisioni}}} \times 100$$
3. **Normalized Airtime Throughput ($S$):** La metrica più importante nelle reti wireless. Indica la frazione di tempo fisico totale speso a inviare **dati utili**:
   $$S = \frac{N_{\text{successi}} \times T_{\text{payload}}}{T_{\text{totale trascorso}}}$$
4. **Average Access Delay ($\bar{D}$):** Tempo medio (in slot fisici) necessario per consegnare un pacchetto: $\bar{D} = T_{\text{totale}} / N_{\text{successi}}$.
5. **Jain's Fairness Index ($J$):** Misura quanto equamente i pacchetti sono distribuiti tra gli $N$ nodi ($J = 1.0$ significa equità perfetta; $J = 1/N$ significa che un solo nodo monopolizza il canale):
   $$J(x) = \frac{\left(\sum_{i=1}^N x_i\right)^2}{N \sum_{i=1}^N x_i^2}$$

### Validazione Matematica con il Modello di Bianchi (2000)
Giuseppe Bianchi (2000) ha formulato il modello matematico esatto (basato su catene di Markov bidimensionali) per calcolare throughput e collisioni di una rete IEEE 802.11 satura. Nel file `src/csma_rl/utils/metrics.py` abbiamo implementato il risolutore numerico delle equazioni di Bianchi:
* Confrontando il nostro simulatore standard con le formule teoriche di Bianchi su 10 nodi, otteniamo **$24.99\%$ di collisioni empiriche contro il $24.96\%$ teorico**. Questo certifica che la fisica del simulatore è fedele allo standard.
* Calcoliamo anche il **limite teorico massimo assoluto ($S^* = 0.5391$ per $N=10$)**, che rappresenta il tetto fisico oltre il quale nessun protocollo ad accesso casuale può andare.

### Astrazioni consapevoli del simulatore (da conoscere per l'orale)
* **Traffico saturo (*Infinite Backlog*):** Ogni nodo ha sempre un pacchetto pronto in coda.
* **Dominio di collisione unico:** Tutti i nodi si sentono reciprocamente (niente terminali nascosti o esposti).
* **Tempo discretizzato a slot virtuali:** DIFS, SIFS e payload sono aggregati nelle durate $T_s$ e $T_c$ per allineare il passo decisionale all'interfaccia Gymnasium.

---

## 3. Gli Algoritmi Confrontati (Dal Più Semplice al Più Avanzato)

Tutti gli algoritmi controllano **esattamente la stessa rete fisica** e scelgono tra le stesse 4 azioni:
$$\text{Azione } a \in \{0, 1, 2, 3\} \implies CW \in \{16, 32, 64, 128\}$$

### Livello 1: Protocollo Statico — IEEE 802.11 BEB (`StandardCSMAAgent`)
La regola standard: parte da $CW=16$, raddoppia a ogni collisione fino a $128$, torna a $16$ dopo un `ACK`. Non apprende nulla.

### Livello 2: Adattamento *Stateless* — Multi-Armed Bandits (`mab_agent.py`)
I Multi-Armed Bandit sono algoritmi leggeri che **non osservano lo stato del canale** (non hanno memoria degli slot passati), ma imparano online quale finestra $CW$ rende meglio basandosi esclusivamente sull'esito fisico ricevuto dalla scheda di rete (`ACK` $= +1.0$ vs. `ACK Timeout` $= -1.5$, meno una piccola penalità per il ritardo di attesa). Abbiamo confrontato 4 strategie classiche:
1. **Pure Greedy ($Q_0 = 0, \epsilon = 0$):** Sceglie sempre la $CW$ con la media storica più alta. *Difetto:* appena un nodo vince una trasmissione con $CW=16$, si blocca su quella scelta monopolizzando il canale (*channel capture*), mentre gli altri nodi restano bloccati su finestre grandi.
2. **Constant $\epsilon$-Greedy ($\epsilon = 0.10$):** Nel $90\%$ dei casi sceglie la $CW$ migliore, ma nel $10\%$ prova una finestra a caso. Questa esplorazione continua impedisce il blocco asimmetrico del Greedy puro.
3. **Optimistic Initial Values ($Q_0 = +2.0, \epsilon = 0$):** Inizializza tutte le finestre a un valore ottimistico ($+2.0$, superiore al reward massimo $+1.0$), costringendo i nodi a provarle tutte all'inizio prima di diventare greedy.
4. **Discounted UCB1 ($c = 1.4, \gamma = 0.985$):** Aggiunge alla stima media un bonus di incertezza $\sqrt{\ln t / N_t}$, esplorando le finestre usate meno di recente e dimenticando gradualmente il passato remoto per adattarsi agli altri nodi.

### Livello 3: Adattamento *Context-Aware* — Deep Q-Networks (`dqn_agent.py`, V1–V4)
A differenza dei Bandit, gli agenti **DQN** utilizzano una rete neurale che osserva lo **stato locale del canale** prima di scegliere la $CW$. Tutti gli $N$ nodi condividono gli stessi pesi della rete neurale (*Parameter Sharing*), ma prendono decisioni in modo **completamente decentralizzato** in base a ciò che osservano localmente. Documentiamo quattro iterazioni progettuali:

* **V1 (Conservative RL):** Stato 2D `[canale_occupato, collisioni_consecutive]`. Reward: $+1$ successo, $-1$ collisione. *Risultato:* i nodi diventano iper-prudenti e scelgono quasi sempre $CW=128$. Le collisioni crollano al $6.72\%$, ma i pacchetti inviati si dimezzano ($5,885$).
* **V2 (Aggressive Reward Shaping):** Stesso stato 2D, ma reward $+10$ sul successo e $-0.1$ per ogni slot di attesa. *Risultato:* **Tragedia dei Beni Comuni**. Tutti i nodi scelgono sempre $CW=16$ per non pagare l'attesa, facendo esplodere le collisioni al **$46.56\%$**.
* **V3 (Channel History State):** Lo stato diventa 6D aggiungendo una finestra mobile degli **ultimi 5 slot del canale** ($H_5$) più le collisioni consecutive. I nodi ora "vedono" quanto è trafficato il canale, ma avendo ancora un reward egoistico ($+5$ successo, $-2$ collisione) continuano a competere troppo ($31.65\%$ collisioni).
* **V4 (Cooperative MARL & Real CSMA Physics — La Soluzione Ottimale):** Combina lo stato 6D con storico del canale ($H_5$) e una **ricompensa cooperativa (*Social Welfare*)**:
  * $+5.0$ al nodo che trasmette con successo;
  * **$+2.0$ ai nodi in attesa che hanno ceduto il passo senza interferire** durante una trasmissione riuscita;
  * $-2.0$ ai nodi che collidono;
  * $-0.05$ se il canale resta completamente vuoto.
  
  Premiando la "cortesia" (*polite deferral*), i nodi imparano spontaneamente a turnarsi senza scambiarsi alcun messaggio di coordinamento.

---

## 4. Architettura del Codice (Come è organizzato il repository)

```text
CSMA-CA-Project/
├── main.py                      # Punto d'ingresso unico (Menu interattivo + CLI)
├── src/csma_rl/
│   ├── envs/csma_env.py         # Simulatore Gymnasium IEEE 802.11 DCF (fisica MAC/PHY)
│   ├── agents/
│   │   ├── baseline.py          # Protocollo standard IEEE 802.11 BEB
│   │   ├── mab_agent.py         # I 4 Multi-Armed Bandit (Greedy, Eps-Greedy, Optimistic, UCB1)
│   │   └── dqn_agent.py         # Rete neurale DQN, Experience Replay e Parameter Sharing
│   └── utils/
│       ├── config.py            # Parametri fisici 802.11 (sigma, Ts, Tc, T_payload) e iperparametri
│       ├── metrics.py           # Risolutore analitico di Bianchi (2000) e Jain's Fairness
│       └── plotting.py          # Generazione grafici di Pareto e curve di apprendimento
├── scripts/
│   ├── run_baseline.py          # Esecuzione singola della Baseline BEB
│   ├── train.py                 # Addestramento modelli DQN (V1-V4)
│   ├── evaluate.py              # Tabella comparativa unificata
│   ├── plot_pareto.py           # Grafico del Fronte di Pareto
│   ├── compare_bandits.py       # Benchmark multi-seed dei 4 Multi-Armed Bandit
│   └── scalability.py           # Stress-test di scalabilità da 5 a 50 nodi
├── models/                      # Pesi salvati (.pth) delle reti addestrate su N=10
├── results/                     # Grafici PNG ad alta risoluzione e metriche JSON
└── tests/                       # 16 test unitari automatici (fisica, agenti, formule Bianchi)
```

---

## 5. Risultati Principali e Cosa Dimostrano

### Scoperta 1: Perché V4 batte il BEB standard ($N = 10$ nodi)
Sulla rete standard a 10 nodi:
* **Baseline BEB:** $25.33\%$ collisioni, Throughput Normalizzato **$S = 0.4784$**, ritardo $41.80$ slot.
* **DQN V4 (Cooperativo):** **$20.37\%$ collisioni**, Throughput Normalizzato **$S = 0.5009$**, ritardo **$39.93$ slot**, Fairness **$0.9984$**.

V4 supera persino il limite teorico analitico del BEB ($S = 0.4969$) perché riduce gli sprechi di tempo dovuti alle collisioni ($T_c = 26\,\sigma$) senza lasciare il canale inutilmente vuoto.

### Scoperta 2: Il confronto tra i 4 Multi-Armed Bandit (*Stateless*)
Testando i 4 Bandit su 5 seed indipendenti a $N = 10$ nodi emerge chiaramente il ruolo dell'esplorazione in ambienti multi-agente non stazionari:
* **Pure Greedy:** Fairness crolla a **$0.7752$** per effetto della cattura del canale.
* **Optimistic Initial Values:** Converge sulle finestre piccole ($48.5\%$ su $CW=16$), causando **$28.42\%$** di collisioni.
* **$\epsilon$-Greedy ($\epsilon=0.10$):** Ristabilisce l'equità ($0.9736$) e batte il BEB ($S = 0.4950$).
* **Discounted UCB1:** Distribuisce le scelte su tutte e 4 le finestre ($32.2\% / 27.6\% / 23.0\% / 17.2\%$) e raggiunge **$S = 0.5134$** a densità fissa $N=10$.

### Scoperta 3: Il Trionfo della Generalizzazione *Zero-Shot* fino a 50 nodi
Il risultato più importante emerge quando prendiamo il modello **DQN V4 addestrato solo su 10 nodi** e lo testiamo senza alcun riaddestramento su reti da **5, 10, 20, 30 e 50 stazioni**:

| Stazioni ($N$) | Baseline BEB ($S$ / Coll. %) | Bandit UCB1 ($S$ / Coll. %) | **DQN V4 Zero-Shot ($S$ / Coll. %)** |
| :---: | :---: | :---: | :---: |
| **5** | $0.5216$ / $15.72\%$ | $0.5251$ / $13.24\%$ | **$0.5307$ / $12.48\%$** |
| **10** | $0.4779$ / $25.42\%$ | $0.4752$ / $26.31\%$ | **$0.5031$ / $20.00\%$** |
| **20** | $0.4233$ / $35.90\%$ | $0.3346$ / $50.95\%$ | **$0.4517$ / $30.47\%$** |
| **30** | $0.3809$ / $43.25\%$ | $0.2134$ / $69.76\%$ | **$0.4205$ / $36.38\%$** |
| **50** | $0.3199$ / $53.30\%$ | $0.0785$ / $89.22\%$ | **$0.3545$ / $47.65\%$** |

* **Perché i Bandit crollano a $N=50$ ($89.22\%$ collisioni, $S=0.0785$)?** Perché sono *stateless*: non vedono lo stato istantaneo del canale e continuano a esplorare finestre piccole anche quando la rete è satura.
* **Perché DQN V4 scala senza conoscere $N$?** Perché l'input della rete neurale non contiene il numero di nodi $N$, ma lo **storico locale degli ultimi 5 slot del canale ($H_5$)**. Quando la rete passa a 50 nodi, il canale risulta quasi sempre occupato (`[1, 1, 1, 1, 1]`): la rete neurale riconosce questo segnale fisico di congestione (già visto durante il training su $N=10$) e allarga automaticamente la Contention Window.

---

## 6. Comandi Rapidi per Eseguire Tutto

```bash
# Menu interattivo completo
python main.py

# Esegue tutta la pipeline sperimentale dall'inizio alla fine
python main.py --all

# Confronto multi-seed tra i 4 Multi-Armed Bandit
python main.py --bandits

# Stress-test di scalabilità da 5 a 50 nodi
python main.py --scalability

# Suite completa dei 16 test unitari
python main.py --test
```
