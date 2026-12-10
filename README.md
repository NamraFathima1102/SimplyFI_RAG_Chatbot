# College Placement & Campus FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Python 3.12**, **Pandas**, **Sentence Transformers**, **FAISS CPU**, **Groq API**, and **Streamlit**. The chatbot answers college admissions, fees, placement, hostel, exam, and campus facility questions strictly from the provided **sample dataset** (`college_faq.csv`).

## Architecture

```text
User Question (Streamlit UI - app.py)
        │
        ▼
Sentence Transformer (all-MiniLM-L6-v2) ──► Query Embedding (L2-normalized)
        │
        ▼
FAISS CPU Index (IndexFlatIP) ────────────► Top-3 Semantic Retrieval + Cosine Scores
        │
        ├── Top Score < 0.35 ─────────────► Exact Fallback:
        │                                   "I could not find this information in the provided dataset."
        ▼
Top Score >= 0.35
        │
        ▼
Groq Chat Completions API (openai/gpt-oss-20b, temperature=0.0)
  • System prompt restricts answers strictly to Retrieved Top-3 Context
  • Returns exact fallback if context does not answer the question
        │
        ▼
Streamlit Chat Response + Expandable Top-3 Source Records & Similarity Scores
```

**Data Ingestion Pipeline (`data_loader.py` → `vector_store.py`):**
1. **Sample Dataset Loading**: `college_faq.csv` (sample college FAQ dataset, 26 raw rows) is loaded via Pandas.
2. **Cleaning**: Missing `question`/`answer` rows are dropped (`1` row), duplicate questions are removed (`1` row), and missing metadata (`category`, `contact_office`) is backfilled, yielding `24` clean FAQ records.
3. **Document Preparation & Indexing**: Each row is converted into a structured text document and indexed in FAISS (`IndexFlatIP`) using normalized `all-MiniLM-L6-v2` embeddings.

## Features

- **Dataset Loading & Cleaning (`data_loader.py`)**: Loads `college_faq.csv` with Pandas, normalizes whitespace, drops rows missing `question` or `answer`, fills missing optional metadata (`category`, `contact_office`, `faq_id`), and removes duplicate questions.
- **Document Preparation (`data_loader.py`)**: Converts each cleaned row into a structured searchable text document (`Category`, `Question`, `Answer`, `Contact Office`).
- **Semantic Embeddings & Vector Search (`vector_store.py`)**: Encodes documents using `all-MiniLM-L6-v2` (normalized vectors) and indexes them in `faiss.IndexFlatIP` for exact cosine similarity search, retrieving the **top 3** matching records.
- **Grounded Groq LLM Pipeline (`rag_pipeline.py`)**: Enforces strict grounding via a similarity threshold (`0.35`) and a constrained system prompt. If the answer is unavailable in the retrieved context, it returns exactly:
  ```text
  I could not find this information in the provided dataset.
  ```
- **Interactive Streamlit UI (`app.py`)**: Includes chat history, user question input, sample question buttons, AI responses, expandable top-3 retrieved source records with similarity scores, and sidebar dataset/model controls.

## Project Structure

```text
SimplyFI_RAG_Chatbot/
├── app.py              # Streamlit chatbot interface
├── college_faq.csv     # Sample college FAQ dataset (26 raw rows -> 24 clean indexed rows)
├── data_loader.py      # Pandas CSV loading, cleaning, and document preparation
├── vector_store.py     # Sentence Transformer embeddings and FAISS CPU index
├── rag_pipeline.py     # Top-3 retrieval, threshold guard, and grounded Groq LLM calls
├── test_chatbot.py     # Automated unit tests and 12-question evaluation suite
├── test_report.md      # Detailed test execution and evaluation report
├── screenshots/        # UI screenshots for assignment submission
│   ├── 01-factual-question.png
│   ├── 02-out-of-dataset.png
│   ├── 03-paraphrased-question.png
│   └── 04-library-question.png
├── requirements.txt    # Python 3.12 compatible dependencies
├── .env.example        # Environment variable template for GROQ_API_KEY
├── .gitignore          # Excludes .env, .venv, and Python cache artifacts
└── README.md           # Project setup and usage guide
```

## Setup & Installation (Python 3.12)

1. **Activate the existing `.venv` virtual environment** (Windows PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   > **Note (Windows Compatibility):** `requirements.txt` pins `scikit-learn==1.5.2` and `faiss-cpu==1.9.0.post1` because newer wheel builds (`scikit-learn 1.10.0`, `faiss-cpu 1.16.1`) can trigger Windows Smart App Control DLL blocks on `.pyd` extensions.

## Configuring the Groq API Key

Never hardcode your API key or commit `.env` to version control.

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` and add your Groq API key (obtained from the [Groq Console](https://console.groq.com/keys)):
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```
   Alternatively, you can set the environment variable in your current PowerShell session:
   ```powershell
   $env:GROQ_API_KEY="gsk_your_actual_groq_api_key"
   ```

## Running the Chatbot

Launch the Streamlit interface using the virtual environment's Python interpreter:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

> **Tip:** Using `python.exe -m streamlit run app.py` is recommended on Windows systems with Application Control enabled, as it executes through the signed Python binary rather than pip's unsigned `streamlit.exe` shim.

Then open the URL shown in your terminal (by default `http://localhost:8501`).

## Running Tests

Run the automated test suite and 12-question evaluation:

```powershell
.\.venv\Scripts\python.exe test_chatbot.py
```

If `GROQ_API_KEY` is configured in `.env`, `test_chatbot.py` runs live Groq API calls; otherwise it uses `MockGroqClient` while executing real Pandas cleaning, `all-MiniLM-L6-v2` embeddings, and FAISS top-3 retrieval.

## Screenshots

Save the four application screenshots inside the `screenshots/` directory using these filenames:

| File | Scenario | Suggested Prompt |
|---|---|---|
| `screenshots/01-factual-question.png` | Factual dataset query & top-3 source cards | *"What is the minimum CGPA required for campus placements?"* |
| `screenshots/02-out-of-dataset.png` | Out-of-dataset refusal fallback | *"What is the capital of France?"* |
| `screenshots/03-paraphrased-question.png` | Paraphrased semantic retrieval query | *"How much do I have to pay each year for B.Tech tuition?"* |
| `screenshots/04-library-question.png` | Campus facilities / library timings query | *"What are the central library timings and book borrowing limits?"* |

![Factual Question](screenshots/01-factual-question.png)
![Out of Dataset Refusal](screenshots/02-out-of-dataset.png)
![Paraphrased Question](screenshots/03-paraphrased-question.png)
![Library Question](screenshots/04-library-question.png)
