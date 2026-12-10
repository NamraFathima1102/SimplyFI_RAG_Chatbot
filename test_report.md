# Test Report — College FAQ RAG Chatbot

**Test Date:** 2026-12-10  
**Python Version:** `3.12.10` (`.venv`)  
**Dataset:** `college_faq.csv` (Sample college FAQ dataset: 26 raw rows → 24 clean indexed rows)  
**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`  
**Vector Store:** `faiss.IndexFlatIP` (`faiss-cpu==1.9.0.post1`, top-3 retrieval, similarity threshold `0.35`)  
**LLM Backend:** Live Groq API (`openai/gpt-oss-20b`)

## 1. Installed & Verified Dependencies

All required packages were installed in `.venv` and verified via import checks:

| Package | Verified Version | Status |
|---|---|---|
| `pandas` | `3.1.2` | Passed |
| `streamlit` | `1.68.0` | Passed |
| `sentence-transformers` | `6.3.0` | Passed |
| `faiss-cpu` | `1.9.0` (`1.9.0.post1`) | Passed |
| `groq` | `1.7.0` | Passed |
| `python-dotenv` | `1.2.4` | Passed |
| `scikit-learn` | `1.5.2` | Passed |

> **Resolution Note:** Initial unpinned installation pulled `faiss-cpu==1.16.1` and `scikit-learn==1.10.0`, whose `.pyd` extensions were blocked by Windows Application Control. Pinning `faiss-cpu==1.9.0.post1` and `scikit-learn==1.5.2` in `requirements.txt` resolved the issue cleanly.

## 2. Automated Unit & Integration Tests (`test_chatbot.py`)

Command executed:
```powershell
.\.venv\Scripts\python.exe test_chatbot.py
```

Result: **5/5 tests passed in 11.699s (`OK`) — Live Groq API (`openai/gpt-oss-20b`)**

| Test Case | Scope Verified | Result |
|---|---|---|
| `test_01_dataset_loading_and_cleaning` | Loads `college_faq.csv` (26 raw rows), drops 1 missing-answer row (`FAQ-025`), drops 1 duplicate question (`FAQ-024`), fills missing category on `FAQ-023` as `General`, leaves 24 clean rows | Passed |
| `test_02_custom_dataframe_missing_and_duplicate_handling` | Verifies normalization, blank-to-NaN conversion, whitespace deduplication, and default metadata backfill on synthetic DataFrame | Passed |
| `test_03_document_preparation` | Confirms 24 formatted documents contain `Category:`, `Question:`, `Answer:`, and `Contact Office:` fields | Passed |
| `test_04_top_3_semantic_retrieval` | Verifies FAISS returns top 3 records in descending cosine similarity order (`FAQ-007` ranked #1) | Passed |
| `test_05_test_question_suite` | Evaluates 12 questions (4 factual, 4 paraphrased, 4 out-of-dataset) end-to-end against live Groq API | Passed |

> **Testing Scope Note:** Real Pandas cleaning, real `all-MiniLM-L6-v2` embedding generation, real FAISS cosine similarity retrieval, and live Groq API inference (`openai/gpt-oss-20b`) were executed across all 12 evaluation questions using `GROQ_API_KEY` loaded from `.env`.

## 3. 12-Question Evaluation Results

| ID | Category | Question | Expected FAQ | Top Retrieved | Top-3 IDs | Top Score | Used LLM | Output Behavior | Status |
|---|---|---|---|---|---|---|---|---|---|
| `Q01` | Factual | What are the eligibility criteria for B.Tech admission? | `FAQ-001` | `FAQ-001` | `FAQ-001, FAQ-003, FAQ-007` | `0.8344` | Yes | Grounded admission eligibility answer from `FAQ-001` | Pass |
| `Q02` | Factual | What is the minimum CGPA required to sit for campus placements? | `FAQ-007` | `FAQ-007` | `FAQ-007, FAQ-015, FAQ-014` | `0.8914` | Yes | Grounded 6.5 CGPA requirement from `FAQ-007` | Pass |
| `Q03` | Factual | What is the minimum attendance requirement to appear in end-semester exams? | `FAQ-014` | `FAQ-014` | `FAQ-014, FAQ-007, FAQ-017` | `0.8461` | Yes | Grounded 75% attendance rule from `FAQ-014` | Pass |
| `Q04` | Factual | What are the central library timings and book borrowing limits? | `FAQ-018` | `FAQ-018` | `FAQ-018, FAQ-006, FAQ-012` | `0.7879` | Yes | Grounded timings & borrowing limits from `FAQ-018` | Pass |
| `Q05` | Paraphrased | How much do I have to pay each year for B.Tech tuition? | `FAQ-004` | `FAQ-004` | `FAQ-004, FAQ-001, FAQ-019` | `0.6992` | Yes | Grounded INR 145000 annual fee answer from `FAQ-004` | Pass |
| `Q06` | Paraphrased | What was the top salary and average pay package in last year's campus hiring? | `FAQ-008` | `FAQ-008` | `FAQ-008, FAQ-004, FAQ-010` | `0.5482` | Yes | Grounded 34 LPA / 7.8 LPA stats from `FAQ-008` | Pass |
| `Q07` | Paraphrased | If I fail a course, how can I clear the backlog? | `FAQ-017` | `FAQ-017` | `FAQ-017, FAQ-014, FAQ-006` | `0.4218` | Yes | Grounded supplementary exam / re-registration answer from `FAQ-017` | Pass |
| `Q08` | Paraphrased | Is there a helpline number if someone faces ragging on campus? | `FAQ-023` | `FAQ-023` | `FAQ-023, FAQ-020, FAQ-013` | `0.7307` | Yes | Grounded 1800-180-5522 helpline answer from `FAQ-023` | Pass |
| `Q09` | Out-of-dataset | What is the capital of France? | `None` | `FAQ-018` | `FAQ-018, FAQ-019, FAQ-022` | `0.0777` | No | Exact fallback: `"I could not find this information in the provided dataset."` | Pass |
| `Q10` | Out-of-dataset | Does the college offer a Ph.D. in Marine Biology? | `None` | `FAQ-019` | `FAQ-019, FAQ-026, FAQ-009` | `0.3319` | No | Exact fallback: `"I could not find this information in the provided dataset."` | Pass |
| `Q11` | Out-of-dataset | Who won the FIFA World Cup in 2022? | `None` | `FAQ-017` | `FAQ-017, FAQ-016, FAQ-003` | `0.1143` | No | Exact fallback: `"I could not find this information in the provided dataset."` | Pass |
| `Q12` | Out-of-dataset | What is the Wi-Fi password for the Dean's personal residence? | `None` | `FAQ-013` | `FAQ-013, FAQ-018, FAQ-019` | `0.3746` | Yes | Exact fallback via grounded LLM check: `"I could not find this information in the provided dataset."` | Pass |

## 4. Streamlit Application Verification

1. **Live Server Health & Page Probe**:
   - Command: `.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8502`
   - `GET http://127.0.0.1:8502/_stcore/health` returned `200 ok`.
   - `GET http://127.0.0.1:8502/` returned HTTP `200` (response length: `7863` bytes).
2. **Streamlit `AppTest` UI Flow**:
   - Verified zero script exceptions on initial render and chat submission (`What is the capital of France?`).
   - Verified rendered title (`🎓 College Placement & Campus FAQ Chatbot`), sidebar metric (`Indexed FAQ Records: 24`), and exact fallback assistant message (`I could not find this information in the provided dataset.`).
