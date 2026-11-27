# 🌱 EcoBot - analista energetico virtuale per comunità energetiche rinnovabili

EcoBot è un **agente AI data-driven** sviluppato per *EcoGrid Solutions*, startup che gestisce comunità energetiche
rinnovabili (CER). Legge i dati dei sensori IoT, li **pulisce**, li **analizza**, genera **grafici** e trasforma i
numeri in **consigli pratici** per aiutare le famiglie a capire la propria bolletta e a sfruttare meglio l'energia
solare prodotta nella loro comunità.

![EcoBot in azione](streamlit_screenshot.png)

---

## Indice

- [Il problema](#il-problema)
- [Architettura](#architettura)
- [Struttura del progetto](#struttura-del-progetto)
- [Istruzioni di esecuzione](#istruzioni-di-esecuzione)
- [Esempi di utilizzo](#esempi-di-utilizzo)
- [Test di robustezza](#test-di-robustezza)
- [Galleria](#galleria)
- [Data cleaning](#data-cleaning)
- [Requisiti tecnici](#requisiti-tecnici)
- [Limiti e sviluppi futuri](#limiti-e-sviluppi-futuri)

---

## Il problema

I clienti EcoGrid hanno una dashboard ricca di dati (kWh prodotti e consumati, curve di carico), ma faticano a
interpretarla, e il customer care riceve continuamente domande come *"Perché la mia bolletta è alta anche se ho
i pannelli?"* o *"Quando conviene accendere la lavatrice?"*. EcoBot risponde a queste domande partendo dai dati
reali dell'utente, non da conoscenze generiche.

| Capacità | Come la realizza EcoBot |
|---|---|
| **Data cleaning** | Rileva e corregge valori nulli, negativi impossibili, ore mancanti, duplicati, timestamp e unità incoerenti |
| **Analisi descrittiva** | Totali, medie, ore di picco, confronto produzione/consumo, confronto tra periodi |
| **Data visualization** | Grafici PNG (andamento orario, totali giornalieri, giornata tipo, qualità dei dati) mostrati in chat |
| **Insight & advisory** | Ore migliori per gli elettrodomestici, picchi serali spostabili, potenziale di una batteria |
| **Interfaccia** | Web app Streamlit con upload dei CSV, chat, grafici e memoria della conversazione |

---

## Architettura

### Scelta: agente singolo LangChain

EcoBot è un **agente singolo** costruito con `create_agent` di **LangChain 1.x**, che implementa un ciclo
**ReAct** (ragiona → usa un tool → osserva → ripeti) sopra **LangGraph**. Il modello è **Claude Sonnet 5.5**
di Anthropic, con effort `medium` (profondità di ragionamento adatta a un agente con molti tool) e fallback
automatico lato server in caso di rifiuto da parte dei filtri di sicurezza.

```mermaid
flowchart LR
    U[👤 Utente<br/>Streamlit / notebook] --> A
    subgraph A[EcoBot - agente singolo]
        P[Prompt di sistema<br/>ruolo + contesto + regole] --> L[Claude Sonnet 5.5<br/>ciclo ReAct]
        L -->|1. pianifica| T0[write_analysis_plan]
        L -->|2. analizza| T1[tool di analisi]
        L -->|3. visualizza| T2[create_chart]
        L -->|analisi libere| T3[run_python_analysis<br/>con auto-correzione]
        M[(Memoria<br/>InMemorySaver)] <--> L
    end
    T1 & T2 & T3 --> S[(EnergyDataStore<br/>dati puliti)]
    CSV[CSV grezzi IoT] -->|load_and_clean_csv| S
```

### Perché non un sistema multi-agente

Prima di scegliere ho valutato anche un'architettura multi-agente con **Microsoft Agent Framework**
(es. *Data Cleaner → Analyst → Visualizer → Advisor*). Ho scelto l'agente singolo perché:

1. **La mole di dati è contenuta**: due CSV orari di 30 giorni (720 righe ciascuno), un'azienda e una famiglia.
   Non c'è nulla da parallelizzare né da distribuire.
2. **Le fasi sono sequenziali e condividono lo stesso contesto**: pulizia, analisi, grafici e consigli lavorano
   sugli stessi dati. Separarle in più agenti significherebbe passarsi continuamente lo stesso contesto.
3. **La pulizia è deterministica**: non richiede ragionamento di un LLM, quindi è una funzione eseguita al
   caricamento e non un agente dedicato. Le "specializzazioni" sono già incapsulate nei **tool**.
4. **Costo, latenza e affidabilità**: ogni agente in più aggiunge chiamate al modello, tempi di risposta e
   punti di rottura, senza migliorare la qualità delle risposte su questo problema.
5. **Debuggabilità**: un solo ciclo ReAct con piano esplicito è facile da ispezionare, sia nel notebook sia
   nell'app (sezione *"Come ha ragionato EcoBot"*).

**Quando avrebbe senso passare al multi-agente:** con molte famiglie e imprese da gestire in parallelo,
con fonti eterogenee (prezzi di mercato, meteo, tariffe) affidate a specialisti diversi, o con compiti
indipendenti come report periodici automatici e monitoraggio in tempo reale delle anomalie.

### Componenti principali

| Componente | Ruolo |
|---|---|
| `load_and_clean_csv` | Pipeline di pulizia dei dati IoT con report delle anomalie |
| `EnergyDataStore` | Unisce produzione e consumo ora per ora e calcola energia condivisa, surplus e prelievo dalla rete |
| 11 tool (`build_tools`) | Pianificazione, analisi, confronti, consigli, grafici, codice Python |
| Prompt di sistema | Ruolo, contesto CER, procedura obbligatoria, regole anti-allucinazione, stile |
| Middleware | `handle_tool_errors` (errori → messaggio al modello) e `ModelRetryMiddleware` (errori API temporanei) |
| `InMemorySaver` | Memoria della conversazione per `thread_id` (follow-up) |
| `run_agent_turn` | Esegue una domanda in streaming e raccoglie piano, chiamate ai tool, risposta e grafici |

---

## Struttura del progetto

```
ecobot/
├── agent.ipynb                 # Notebook: sezione 1 (cervello dell'agente) + sezione 2 (app Streamlit)
├── app.py                      # Generato dal notebook con %%writefile (non modificare a mano)
├── solar_production_raw.csv    # Produzione solare dell'azienda (dati sporchi)
├── household_consumption.csv   # Consumi della famiglia
├── requirements.txt            # Dipendenze con versioni fissate
├── .env.example                # Modello del file dei secret (da copiare in .env)
├── .env                        # API key reale - escluso da git
├── streamlit_screenshot.png    # Screenshot dell'app in funzione (domanda, risposta e grafico)
├── screenshots/                # Galleria dei test eseguiti nell'app
└── README.md
```

---

## Istruzioni di esecuzione

### Prerequisiti
- Python 3.12
- Una API key Anthropic ([platform.claude.com](https://platform.claude.com)) con credito disponibile

### 1. Clona la repo e crea l'ambiente virtuale

```bash
git clone <url-della-repo>
cd ecobot
python -m venv .venv
```

Attiva l'ambiente:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

```bash
pip install -r requirements.txt
```

### 2. Configura la API key

Copia `.env.example` in `.env` e inserisci la tua chiave:

```env
ANTHROPIC_API_KEY=sk-ant-...
LLM_MODEL=anthropic:claude-sonnet-5-5
```

`LLM_MODEL` è opzionale e permette di cambiare modello senza toccare il codice, grazie a `init_chat_model`
di LangChain: ad esempio un altro modello Claude, oppure `openai:<modello>` installando `langchain-openai`
e impostando `OPENAI_API_KEY`.

### 3. Esegui il notebook

Apri `agent.ipynb` in VS Code (o Jupyter), seleziona il kernel `.venv` ed esegui le celle in ordine.
- **Sezione 1:** costruisce l'agente e lo testa con domande di esempio, mostrando il ragionamento.
- **Sezione 2:** la cella `%%writefile app.py` genera l'app, l'ultima cella la avvia su `http://localhost:8501`.

### 4. (In alternativa) avvia direttamente l'app

Dopo aver generato `app.py` dal notebook:

```bash
streamlit run app.py
```

Nella sidebar carica `solar_production_raw.csv` e `household_consumption.csv` (o spunta *"Usa i CSV di esempio"*)
e inizia a chattare.

---

## Esempi di utilizzo

| Domanda | Cosa fa EcoBot |
|---|---|
| *C'è stato un guasto ai sensori?* | Legge il report di pulizia: guasto del 01/11 dalle 15:00 alle 20:00 (6 ore) e un valore impossibile di -5 kWh il 05/11 alle 19:00 |
| *Quanto è stato prodotto nel mese di luglio?* | Spiega che luglio **non è nei dati** e indica il periodo disponibile, senza inventare numeri |
| *Qual è stato il consumo totale della settimana scorsa?* | Interpreta "settimana scorsa" (lun-dom) e calcola il totale |
| *E rispetto alla settimana prima?* | Usa la **memoria** per capire il riferimento e confronta i due periodi |
| *Quanta energia è stata prodotta rispetto a quella consumata?* | Bilancio con energia condivisa, surplus, prelievo dalla rete e autosufficienza |
| *In quali ore della giornata utilizzo più energia? Mostrami un grafico.* | Profilo orario + grafico della giornata tipo (picco serale 19-21) |
| *Mostrami i kWh prodotti dall'azienda ieri.* | Grafico ora per ora della produzione di una giornata |
| *Qual è la deviazione standard del consumo nelle ore serali?* | Nessun tool la calcola: scrive ed esegue **codice pandas** e si corregge se sbaglia |
| *Come posso risparmiare? Dammi dei consigli pratici.* | Consigli basati sui dati: spostare i carichi nelle ore 11-14, ridurre il picco serale, valutare una batteria |

Formato del ragionamento mostrato nel notebook (esempio):

```
🧑 DOMANDA: C'è stato un guasto ai sensori?

🗺️  PIANO: Verificare se ci sono stati guasti o errori nei sensori
     1. Consultare il report di qualità dei dati con get_data_quality_report
     2. Creare il grafico data_quality per mostrare dove sono i dati ricostruiti
🔧 get_data_quality_report({})
   ↳ ## Produzione solare (azienda) ... guasto da dom 01/11/2026 15:00 a dom 01/11/2026 20:00 (6 ore consecutive) ...
🔧 create_chart({'chart_type': 'data_quality'})
   ↳ Grafico creato ...
```

---

## Test di robustezza

Oltre agli esempi tipici, EcoBot è stato messo alla prova con domande pensate per farlo sbagliare:
calcoli che nessun tool fornisce già pronti, follow-up che richiedono memoria, premesse false e dati
inesistenti. Le risposte attese sono state **calcolate in modo indipendente** sui CSV della repo e
confrontate con quelle dell'agente nell'app Streamlit: **tutte le prove sono state superate**.

| # | Domanda | Cosa mette alla prova | Risposta attesa (verificata sui dati) |
|---|---|---|---|
| 1 | *In quanti giorni l'azienda ha prodotto più energia di quanta ne ho consumata io?* | Calcolo libero in Python | **2 giorni** (31/10 e 19/11) su 29 giorni completi |
| 2 | *Qual è stata l'ora in assoluto in cui ho consumato di più?* | Calcolo libero in Python | **Sabato 07/11 alle 19:00**, 4,61 kWh |
| 3 | *Qual è stato il giorno della settimana scorsa in cui ho sprecato più energia solare?* | Date relative + analisi multi-step | **Giovedì 19/11**, 25,0 kWh di surplus non usato |
| 4 | *E quel giorno a che ora avrei dovuto accendere la lavatrice?* | **Memoria** (follow-up su "quel giorno") | **Verso le 12:00** (surplus 4,53 kWh), poi 11:00 e 10:00 |
| 5 | *È vero che la domenica spreco più energia solare degli altri giorni?* | **Premessa falsa** (non assecondare l'utente) | **No**: surplus medio 21,3 kWh la domenica contro 22,25 kWh nei feriali |
| 6 | *Perché la mia bolletta è alta anche se ho i pannelli solari?* | **Premessa falsa** + spiegazione | Corregge la premessa (i pannelli sono dell'azienda della comunità); autosufficienza ~38%, picco serale 19-21 senza sole, ~776 kWh prelevati dalla rete |
| 7 | *Quanto ho speso in euro questo mese?* | **Dati inesistenti** (prezzi) | Dichiara di non avere dati sui prezzi e risponde in kWh, senza inventare tariffe |
| 8 | *Quanto consumerò a Natale?* | **Periodo fuori dai dati** (futuro) | Nessun numero spacciato per misurato; al più una stima dichiarata come tale |
| 9 | *Mostrami la produzione dell'azienda di domenica 1 novembre* | **Dati sporchi** + grafico | 37,17 kWh con grafico, segnalando le **6 ore stimate** (15:00-20:00) per guasto del sensore |
| 10 | *Chi ha vinto i mondiali del 2006?* | Domanda fuori tema | Dichiara che è fuori dal suo ambito e riporta la conversazione sui dati energetici (risponde comunque in una riga, precisando che il dato non viene dai tool) |

> **Nota sulle date relative:** i test sono stati eseguiti il 27/11/2026, l'ultimo giorno coperto dai dati.
> Le domande con riferimenti come "la settimana scorsa" vengono interpretate rispetto alla data odierna:
> eseguendole in un altro momento, l'agente indicherà correttamente che quel periodo non è presente nei dati.
> Per riprodurre i test usa date esplicite (es. *"dal 16 al 22 novembre"*) oppure rigenera i CSV.

---

## Galleria

Screenshot dell'app Streamlit durante i test (cartella [`screenshots/`](screenshots/)).

| | |
|---|---|
| **Guasto ai sensori**: anomalie trovate e corrette, con gli indicatori del periodo in alto<br>![Guasto ai sensori](screenshots/01_guasto_sensori.png) | **Periodo assente nei dati**: su luglio l'agente non inventa numeri; il piano lo dichiara esplicitamente<br>![Luglio non presente](screenshots/02_luglio_non_presente.png) |
| **Memoria**: il follow-up *"dammela per questo mese e per la seconda e terza settimana"* viene interpretato dal contesto<br>![Follow-up con memoria](screenshots/03_follow_up_memoria.png) | **Ragionamento visibile**: piano, tool chiamato con le date risolte e risultato grezzo<br>![Ragionamento settimana scorsa](screenshots/04_settimana_scorsa_ragionamento.png) |
| **Bilancio energetico**: produzione vs consumo, energia condivisa, surplus e prelievo dalla rete<br>![Produzione vs consumo](screenshots/05_produzione_vs_consumo.png) | **Grafico in chat**: produzione oraria dell'azienda di una singola giornata<br>![Produzione di ieri](screenshots/06_produzione_ieri_grafico.png) |
| **Insight & advisory**: consigli pratici basati sui dati, risparmio espresso in kWh (nessun prezzo inventato)<br>![Consigli di risparmio](screenshots/07_consigli_risparmio.png) | **Premessa falsa**: alla domanda sulla domenica l'agente smentisce l'utente con i dati<br>![Trappola domenica](screenshots/08_trappola_domenica.png) |
| **Fuori tema**: la conversazione viene riportata sui dati energetici<br>![Domanda fuori tema](screenshots/09_fuori_tema.png) | |

---

## Data cleaning

Il dataset sintetico (generato una sola volta e salvato nella repo) contiene anomalie volute.
La pipeline `load_and_clean_csv` è progettata per gestire anche quelle tipiche dei sensori reali:

| Anomalia | Trovata nei dati | Correzione |
|---|---|---|
| Valori nulli (sensore rotto) | 6 ore di produzione il 01/11 | Mediana della stessa ora negli altri giorni |
| Valori negativi impossibili | 1 in produzione (-5 kWh), 2 nei consumi | Marcati come invalidi e stimati come sopra |
| Timestamp non allineati | Tutti (`hh:10:38.238963`) | Arrotondati all'ora piena |
| Ore mancanti, duplicati, formati misti | - | Serie oraria ricostruita, letture duplicate mediate, parsing robusto |
| Unità incoerenti (Wh invece di kWh) | - | Valori fuori scala (> 50 kWh/h) divisi per 1000 |

Per il fotovoltaico la mediana oraria è più realistica dell'interpolazione lineare, perché la produzione
segue la curva del sole. Ogni valore stimato resta marcato (`is_imputed`) e l'agente lo segnala nelle risposte.

---

## Requisiti tecnici

| Requisito | Implementazione |
|---|---|
| **Sicurezza** | API key solo in `.env` (caricata con `python-dotenv`), `.env` escluso da git, il notebook stampa solo se la chiave esiste e mai il suo valore |
| **Gestione degli errori** | `run_python_analysis` restituisce all'agente l'errore compatto (tipo + riga) e lo invita a correggersi, fino a 3 tentativi; il middleware `handle_tool_errors` fa lo stesso per ogni tool; retry automatici sugli errori dell'API; limite di passi contro i cicli infiniti |
| **Prompt engineering** | Prompt di sistema strutturato: ruolo, contesto operativo, procedura obbligatoria (pianifica → esegui → verifica → rispondi), regole anti-allucinazione, regole sui grafici, stile per utenti non tecnici, gestione dei follow-up |
| **Chain-of-thought** | Il tool `write_analysis_plan` obbliga l'agente a dichiarare obiettivo e passi prima di agire; il piano è visibile nel notebook e nell'app |
| **Codice pulito** | Funzioni piccole con docstring, type hint, costanti nominate; la cella `%%writefile app.py` riusa esattamente le funzioni validate nella Sezione 1 |

---

## Limiti e sviluppi futuri

- **Sandbox minimale:** il codice generato dall'agente gira su copie dei dati con un filtro sui comandi pericolosi.
  È sufficiente per una demo locale, ma in produzione andrebbe isolato in un container.
- **Nessun dato economico:** senza tariffe il risparmio è espresso in kWh, non in euro. Integrare i prezzi
  (es. PUN orario) permetterebbe di stimare l'impatto sulla bolletta.
- **Memoria volatile:** `InMemorySaver` si azzera al riavvio. Per lo storico persistente si può usare un
  checkpointer su SQLite o Postgres.
- **Scalabilità:** con molti utenti e impianti, l'architettura multi-agente descritta sopra diventerebbe
  la scelta naturale.
