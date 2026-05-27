# Agente DQN per il Gioco Knister

Questo progetto implementa un agente **Deep Q-Network (DQN)** per il gioco [Knister](https://de.wikipedia.org/wiki/W%C3%BCrfel-Bingo). L'obiettivo è apprendere una policy che massimizzi il punteggio finale scegliendo in quale cella della griglia 5x5 piazzare il valore del lancio corrente (somma di 2 dadi).

## Struttura del Progetto

### api del gioco

Il file `api.py` contiene l'implementazione del gioco:

- `KnisterGame`: gestisce la griglia, le azioni disponibili, il lancio dei dadi e lo scoring.
- `choose_action(action)`: piazza il valore corrente in una cella, aggiorna lo score incrementale (`last_score`) e lancia i dadi per lo step successivo.
- Eccezioni (`InvalidAction`, `NoDice`, ...): usate per segnalare mosse non valide o stati incoerenti.

### DQN

Il codice DQN è organizzato in moduli dentro la cartella `knister_dqn/`:

- `knister_dqn/env.py`: contiene l'ambiente `KnisterEnv` che avvolge `KnisterGame` per l'interazione con l'agente.
- `knister_dqn/QNet.py`: contiene la rete neurale `QNet`.
- `knister_dqn/replay_buffer.py`: contiene `ReplayBuffer`.
- `knister_dqn/dqn.py`: contiene l'agente `DQN` (policy net + target net).
- `knister_dqn/training.py`: contiene il loop di training (`train(...)`).
- `knister_dqn/utils.py`: contiene utility varie (es. salvataggio/caricamento checkpoint, gestione RNG).

### Notebook
Per l'addestramento e l'inferenza sono forniti due notebook:

- `train.ipynb`: addestramento
- `inference.ipynb`: inferenza/valutazione

## Rappresentazione dello stato

Per permettere alla rete neurale di interpretare correttamente la situazione di gioco senza dover apprendere le relazioni ordinali tra i numeri (che in Knister sono categorie più che valori), lo stato è codificato in **one-hot**:

- **Input layer = 286 feature**
	- Griglia: 25 celle × 11 valori possibili (2...12) → 275
	- Dado corrente: 11 valori possibili → 11

Questa rappresentazione facilita l'individuazione di pattern visivi sulla griglia da parte del modello.

## Architettura della rete (QNet)

La Q-Network che approssima $Q(s,a)$ è una *fully-connected*:

* **Input**: 286 features.
* **Hidden Layers**:
        1. Linear (286  256) + ReLU
        2. Linear (256  256) + ReLU
        3. Linear (256  128) + ReLU
* **Output**: 25 neuroni lineari, corrispondenti ai Q-value per ciascuna cella della griglia.

## Action Masking

Poiché non è possibile sovrascrivere una cella occupata:

* Viene generata una maschera booleana delle azioni valide.
* Durante la selezione dell'azione (sia in training che in inferenza), i Q-value delle azioni non valide vengono forzati a un valore molto negativo (`-1e9`) prima dell'operazione di `argmax`.
* Nel calcolo della *loss* (Bellman Update), il Q-value dello stato successivo ($\max Q(s', a')$) considera solo le azioni consentite dalla maschera futura.

## Strategia di Reward

Il **reward base del gioco ($R_{game}$)** corrisponde all'incremento del punteggio dopo ogni mossa. 

Sebbene il gioco fornisca feedback parziali (es. una coppia dà subito punti), il reward associato alle Scale presenta diversi problemi: è sparso e fortemente ritardato nel tempo.

1. Una scala assegna punti solo se completata (5 numeri consecutivi).

2. Le mosse intermedie (es. il 1°, 2° o 3° numero di una scala) hanno spesso $R_{game} = 0$.

3. Senza incentivi, l'agente DQN converge verso strategie "greedy" a breve termine (es. Full House o Tris), poiché garantiscono reward immediati e non richiedono pianificazione su 5 celle.

Per mitigare questo problema, è stata implementata una funzione di Reward Shaping che guida l'esplorazione:

$$R_{tot} = R_{game} + R_{shaping}$$

La componente $R_{shaping}$ è calcolata attraverso due meccaniche:

1. **Incentivo di costruzione**
Viene assegnato un Bonus Adiacenza fisso di $+0.3$ se il numero piazzato è matematicamente consecutivo ad almeno un vicino ortogonale già presente.
Questo serve per suggerire all'agente che posizionare numeri vicini in valore è uno stato desiderabile, indipendentemente dal punteggio immediato.

2. **Penalità per rottura scala**
Questa serve per insegnare all'agente a preservare le scale.
Se una mossa rompe la possibilità matematica di chiudere una scala su una linea promettente, già parzialmente riempita con numeri distinti e range corretto, viene applicata una penalità proporzionale al numero di celle già occupate su quella linea.
L'agente impara così che più una scala è vicina al completamento, più è "pericoloso" piazzare un numero che non c'entra nulla, proteggendo così gli investimenti a lungo termine.

## Setup di addestramento

Il training loop segue lo standard DQN con **Target Network**:

1. **Experience Replay**: Le transizioni $(s, a, r, s', done)$ vengono salvate nel buffer.
2. **Soft Update**: I pesi della Target Network vengono aggiornati lentamente verso la rete di valutazione usando il parametro $\tau$, garantendo un target mobile più stabile per l'equazione di Bellman.
3. **Valutazione Periodica**: Ogni `EVAL_FREQ` episodi, l'esplorazione viene disattivata ($\epsilon=0$) e l'agente gioca un set di partite per misurare la reale performance (curva rossa nel grafico).

## Parametri Utilizzati

I seguenti iperparametri (configurabili in `01_train.ipynb`) sono quelli usati per ottenere i checkpoint e la curva `training_curve.png` presenti nella root.

### DQN

- **`BATCH_SIZE = 64`**: compromesso tra stabilità degli aggiornamenti e costo computazionale per update.
- **`MEMORY_SIZE = 100000`**: replay buffer grande per ridurre correlazioni temporali e aumentare varietà delle transizioni.
- **`LEARN_STEP = 5`**: aggiorna la rete ogni 5 step ambientali (meno overhead e meno rumore rispetto all'update ad ogni step).
- **`LEARNING_RATE = 1e-4`**: rate conservativo per limitare instabilità dovuta alla stochasticità dei dadi.
- **`TAU = 1e-3`**: soft update lento della target network, rendendo più stabile il target nel Bellman update.
- **`GAMMA = 0.99`**: valorizza reward futuri, utile per strategie con pianificazione (es. scale).

### Esplorazione ($\epsilon$-greedy)

- **`EPS_START = 1.0`**: esplorazione massima in fase iniziale.
- **`EPS_END = 0.005`**: mantiene una quota minima di esplorazione.
- **`EPS_DECAY = 0.999985`**: decadimento molto lento per evitare convergenza prematura su strategie greedy.

### Training / Stop criteria

- **`MAX_STEPS = 25`**
- **`EPISODES = None`**
- **`TARGET_SCORE = 65`**
- **`SEED = 42`**

### Valutazione durante training

- **`RECENT_EPISODES = 500`**
- **`EVAL_FREQ = 2000`**
- **`EVAL_EPISODES = 500`**
- **`SAVE_PATH = 'checkpoint.pth'`**
- **`CHECKPOINT_PATH = None`**



## Checkpoint

Nella root del progetto, i checkpoint salvati contengono due file distinti:

- `checkpoint.pth`: **pesi** della rete (`net_eval.state_dict()`). È il file necessario per fare inferenza.
- `checkpoint_state.pth`: **stato di training** per riprendere un addestramento in modo coerente. Contiene:
	- pesi target (`target_state_dict`)
	- stato dell'ottimizzatore (`optimizer_state_dict`)
	- replay buffer (`replay_buffer`)
	- metadati di training (es. `episode`, `epsilon`, `scores`, `eval_scores`, `best_eval_score`)
	- stati RNG (Python/NumPy/PyTorch) per riproducibilità

Nota: quando viene salvato un checkpoint `X.pth`, lo stato viene salvato automaticamente in `X_state.pth`.

## Istruzioni per l'uso

### Dipendenze

Installare i requisiti:

```bash
pip install -r requirements.txt
```

### Training

`train.ipynb`.

Nella cella di Configurazione si possono impostare i seguenti iperparametri:

| Parameter Name | Description | Accepted Values |
| --- | --- | --- |
| **`BATCH_SIZE`** | Number of training experiences sampled from the Replay Buffer for each gradient descent update. | Positive integers |
| **`MEMORY_SIZE`** | Maximum capacity of the Experience Replay Buffer; older experiences are discarded when full. | Positive integers |
| **`LEARN_STEP`** | Interval (measured in environment steps) at which the agent performs a learning update. | Positive integers |
| **`LEARNING_RATE`** | The step size for the Adam optimizer during weight updates of the Policy Network. | Small positive floats |
| **`TAU`** | Coefficient for the "soft update" of target network parameters. | Floats in range 0.0 to 1.0 |
| **`GAMMA`** | Discount factor used to determine the importance of future rewards in the Bellman equation. | Floats in range 0.0 to 1.0 |
| **`EPS_START`** | Starting value of $\epsilon$ for the $\epsilon$-greedy policy; represents maximum exploration. | Floats in range 0.0 to 1.0 |
| **`EPS_END`** | Minimum value of $\epsilon$; ensures the agent maintains a baseline level of exploration. | Floats in range 0.0 to 1.0 |
| **`EPS_DECAY`** | Multiplicative factor applied to $\epsilon$ after each episode to gradually reduce randomness. | Floats in range 0.0 to 1.0 |
| **`MAX_STEPS`** | Maximum number of actions the agent can take per episode (fixed at 25 for Knister's 5x5 grid). | Positive integers |
| **`EPISODES`** | Total number of training episodes; if set to `None`, training relies on the `TARGET_SCORE`. | Positive integers or `None` |
| **`TARGET_SCORE`** | Performance threshold (average score over `RECENT_EPISODES`) that triggers early stopping of the training process. | Numbers |
| **`SEED`** | Global random seed for reproducibility. | Non-negative integers |
| **`RECENT_EPISODES`** | The window of recent episodes used to calculate the moving average for performance tracking. | Positive integers |
| **`EVAL_FREQ`** | Episode-based frequency at which the agent's current policy is tested without exploration ($\epsilon=0$). | Positive integers |
| **`EVAL_EPISODES`** | Number of episodes to run during each evaluation. | Positive integers |
| **`SAVE_PATH`** | Path/filename used to save the final checkpoint (model weights + training state). | Valid path string (ends with `.pth`) |
| **`CHECKPOINT_PATH`** | Path to an existing checkpoint used to resume training (same format as `SAVE_PATH`). | Valid path string or `None` |

### Inferenza / Valutazione

`02_inference.ipynb`.

Nella cella di **CONFIGURAZIONE** si impostano:

- `CHECKPOINT_PATH`: percorso del file `.pth` con i pesi salvati
- `N_EPISODES`: numero di partite da giocare in valutazione

Il notebook istanzia comunque la classe `DQN(...)` (che richiede alcuni parametri come `GAMMA`, `TAU`, ecc.).
Questi valori non modificano la forward pass in inferenza, ma necessitano di essere coerenti con il training.

Valori usati in questo progetto:

- `BATCH_SIZE = 64`
- `MEMORY_SIZE = 100000`
- `LEARN_STEP = 5`
- `LEARNING_RATE = 1e-4`
- `TAU = 1e-3`
- `GAMMA = 0.99`

## Risultati

L'agente ha mostrato una curva di apprendimento costante. Come evidenziato dal grafico `training_curve.png`:

![](training_curve.png)

* **Performance Iniziale**: la policy parte da ~20 punti medi (comportamento casuale).

* **Fase 1 (crescita rapida)**: nei primi ~200k episodi la curva di valutazione sale rapidamente fino a ~50 punti medi.

* **Fase 2 (plateau)**: segue una lunga fase di assestamento (~200k–1.0M episodi) con valutazione intorno a ~52–54. 
    * Un’interpretazione coerente con l’implementazione è che, in questa fase, l’agente stia “spostando” la strategia da combinazioni a reward immediato verso la costruzione delle **scale**; inoltre il soft update della target network (con `TAU` piccolo) rende l’aggiornamento dei target (anche se stabile) lento.

* **Risultati finali**: tra ~1.0M e ~1.3M episodi si osserva il miglioramento finale, portando l'agente a stabilizzarsi intorno ai ~60 punti medi; arrivando a fine training (~2.0M episodi) con una valutazione media tra **63–65 punti**.