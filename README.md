# SaveSage++

SaveSage++ is a Python-based multi-agent credit card optimizer for Indian users. It takes a user's spending description, converts it into a structured spending profile, simulates the net reward value of multiple credit cards, and then generates a recommendation with document-backed follow-up answers.

This repository is currently focused on the command-line workflow only.

For a public GitHub clone, the project now supports a deterministic demo mode that does not require a Groq API key:

```bash
python main.py --simulate-only
```

## What the project does

The system runs in 3 stages:

1. `ProfilingAgent`
   Converts free-text lifestyle and spending input into a structured monthly and annual spending ledger.

2. `SimulationAgent`
   Runs deterministic calculations on the spending ledger and `knowledge_base/card_rules.json` to rank cards by net reward value.

3. `GenerationAgent`
   Uses the simulation winner plus retrieved PDF clauses from a ChromaDB vector store to explain the recommendation and answer follow-up questions.

## Project structure

```text
financial_optimizer_5/
|-- agents/
|   |-- profiler_agent.py
|   |-- simulation_agent.py
|   `-- generation_agent.py
|-- data/
|   |-- raw_docs/              # credit card PDFs used for RAG ingestion
|   `-- processed_docs/        # generated spending ledger output
|-- knowledge_base/
|   `-- card_rules.json        # structured card rules for simulation
|-- rag/
|   |-- chunking.py
|   |-- ingest.py
|   |-- retriever.py
|   `-- vector_store/          # generated ChromaDB store
|-- simulation/
|   |-- reward_calculator.py
|   |-- cost_calculator.py
|   `-- net_value.py
|--assets/
|  |--screenshots/
|      |-screenshot_1.png
|      |-screenshot_2.png
|      |-screenshot_3.png
|      |-screenshot_4.png
|      |-screenshot_5.png
|      |-screenshot_6.png
|      |-screenshot_7.png
|      |-screenshot_8.png
|      |-screenshot_9.png
|      |-screenshot_10.png
`-- main.py
```

## How it works

### 1. User profiling

The profiler asks the user to describe their spending habits in plain English, then sends that description to Groq to extract a JSON spending profile across categories such as groceries, dining, fuel, travel, and utilities.

The profile is then:

- validated
- shown back to the user for correction
- annualized
- saved to `data/processed_docs/spending_ledger.json`

### 2. Card simulation

The simulation layer is fully deterministic. It reads:

- the generated spending ledger
- the card metadata in `knowledge_base/card_rules.json`

It then calculates:

- total reward earned
- fee and surcharge costs
- net reward value (NRV)
- full ranking across the supported portfolio

### 3. Recommendation + Q&A

The generation layer:

- maps the winning card to its vector-store identifier
- retrieves relevant chunks from official card PDFs in ChromaDB
- generates a short recommendation
- supports follow-up questions using either:
  - `card_rules.json` for structured questions like fees and reward rates
  - retrieved PDF chunks for policy/details questions

## Requirements

- Python 3.11+ recommended
- Internet access for Groq API calls
- Local PDF corpus inside `data/raw_docs/`

For the full LLM-powered flow you also need:

- a local `.env` file with `GROQ_API_KEY`

Python packages used by the codebase:

- `chromadb`
- `pdfplumber`
- `rapidfuzz`
- `tqdm`
- `sentence-transformers`

You can install them with:

```bash
pip install chromadb pdfplumber rapidfuzz tqdm sentence-transformers
```

Or install from the included dependency file:

```bash
pip install -r requirements.txt
```

Recommended fresh-clone setup:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Environment variables

Create a local `.env` file in the project root folder which should contain the following:


- GROQ_API_KEY=<your_api_key_here>


The agents automatically read `.env` from the project root at runtime.

## Running the project

From the project root:

```bash
python main.py
```

The application runs as an interactive terminal program.

That will:

1. ask for a spending description
2. generate and confirm a spending ledger
3. simulate all cards
4. recommend the best card
5. open an interactive follow-up Q&A loop

If you want to test the public repo without setting up Groq first, run:

```bash
python main.py --simulate-only
```

That mode reuses the existing `data/processed_docs/spending_ledger.json` and runs only the deterministic ranking pipeline.

## Building the vector database

If the vector store does not exist yet, build it from the PDFs in `data/raw_docs/`:

```bash
python rag/ingest.py
```

This creates the local Chroma database under `rag/vector_store/`.

## Data files

- `knowledge_base/card_rules.json`
  Structured reward rates, fees, exclusions, and metadata used for deterministic scoring.

- `data/raw_docs/`
  Source PDF documents such as MITC, T&C, FAQ, KFS, and benefit guides.

- `data/processed_docs/spending_ledger.json`
  Generated output from the profiling step.

## Notes before pushing to GitHub

This repository contains generated artifacts and local database files that should not usually be committed, which is why they are excluded in `.gitignore`.

Important: if a real API key was previously committed locally, rotate that key and avoid publishing it. Moving the code to environment variables protects future commits, but it does not erase older history automatically.


## SCREENSHOTS

### Profiling Agent

![Profiling Agent Step 1](assets/screenshots/screenshot_1.png)

![Profiling Agent Step 2](assets/screenshots/screenshot_2.png)

![Profiling Agent Step 2](assets/screenshots/screenshot_3.png)

![Profiling Agent Step 2](assets/screenshots/screenshot_4.png)

### Simulation 

![Simulation Output](assets/screenshots/screenshot_5.png)

### Generation Agent 

![Generation output](assets/screenshots/screenshot_6.png)

### Q & A Followup

![qna output](assets/screenshots/screenshot_7.png)

![qna output](assets/screenshots/screenshot_8.png)

![qna output](assets/screenshots/screenshot_9.png)

![qna output](assets/screenshots/screenshot_10.png)



