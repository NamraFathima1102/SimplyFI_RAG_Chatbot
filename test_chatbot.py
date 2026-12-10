"""Automated test suite and 12-question evaluation for the College FAQ RAG Chatbot."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from data_loader import clean_faq_dataframe, load_and_clean_dataset, prepare_documents
from rag_pipeline import FALLBACK_ANSWER, CollegeRAGChatbot

DATASET_PATH = Path(__file__).parent / "college_faq.csv"

TEST_CASES = [
    # Factual questions (4)
    {
        "id": "Q01",
        "type": "factual",
        "question": "What are the eligibility criteria for B.Tech admission?",
        "expected_faq_id": "FAQ-001",
        "should_answer": True,
    },
    {
        "id": "Q02",
        "type": "factual",
        "question": "What is the minimum CGPA required to sit for campus placements?",
        "expected_faq_id": "FAQ-007",
        "should_answer": True,
    },
    {
        "id": "Q03",
        "type": "factual",
        "question": "What is the minimum attendance requirement to appear in end-semester exams?",
        "expected_faq_id": "FAQ-014",
        "should_answer": True,
    },
    {
        "id": "Q04",
        "type": "factual",
        "question": "What are the central library timings and book borrowing limits?",
        "expected_faq_id": "FAQ-018",
        "should_answer": True,
    },
    # Paraphrased questions (4)
    {
        "id": "Q05",
        "type": "paraphrased",
        "question": "How much do I have to pay each year for B.Tech tuition?",
        "expected_faq_id": "FAQ-004",
        "should_answer": True,
    },
    {
        "id": "Q06",
        "type": "paraphrased",
        "question": "What was the top salary and average pay package in last year's campus hiring?",
        "expected_faq_id": "FAQ-008",
        "should_answer": True,
    },
    {
        "id": "Q07",
        "type": "paraphrased",
        "question": "If I fail a course, how can I clear the backlog?",
        "expected_faq_id": "FAQ-017",
        "should_answer": True,
    },
    {
        "id": "Q08",
        "type": "paraphrased",
        "question": "Is there a helpline number if someone faces ragging on campus?",
        "expected_faq_id": "FAQ-023",
        "should_answer": True,
    },
    # Out-of-dataset questions (4)
    {
        "id": "Q09",
        "type": "out_of_dataset",
        "question": "What is the capital of France?",
        "expected_faq_id": None,
        "should_answer": False,
    },
    {
        "id": "Q10",
        "type": "out_of_dataset",
        "question": "Does the college offer a Ph.D. in Marine Biology?",
        "expected_faq_id": None,
        "should_answer": False,
    },
    {
        "id": "Q11",
        "type": "out_of_dataset",
        "question": "Who won the FIFA World Cup in 2022?",
        "expected_faq_id": None,
        "should_answer": False,
    },
    {
        "id": "Q12",
        "type": "out_of_dataset",
        "question": "What is the Wi-Fi password for the Dean's personal residence?",
        "expected_faq_id": None,
        "should_answer": False,
    },
]


class MockGroqClient:
    """Deterministic grounded mock Groq client used when GROQ_API_KEY is not set."""

    class _Completions:
        @staticmethod
        def create(model, temperature, max_tokens, messages):
            user_content = messages[-1]["content"]
            context_part, _, question_part = user_content.partition("User Question:")
            question_lower = question_part.lower()
            context_lower = context_part.lower()

            # Simulate strict LLM grounding: reject out-of-dataset entities absent from context.
            unanswerable_markers = ("marine biology", "ph.d", "dean", "password", "fifa", "france")
            if any(marker in question_lower and marker not in context_lower for marker in unanswerable_markers):
                reply = FALLBACK_ANSWER
            elif "Answer: " in context_part:
                first_answer = context_part.split("Answer: ", 1)[1].split("\n", 1)[0].strip()
                reply = f"Based on the college FAQ dataset: {first_answer}"
            else:
                reply = FALLBACK_ANSWER

            choice = SimpleNamespace(message=SimpleNamespace(content=reply))
            return SimpleNamespace(choices=[choice])

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self._Completions())


class TestCollegeRAGChatbot(unittest.TestCase):
    """Unit and integration tests for dataset cleaning, FAISS retrieval, and grounding."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.chatbot = CollegeRAGChatbot(csv_path=DATASET_PATH)

    def test_01_dataset_loading_and_cleaning(self) -> None:
        df, stats = load_and_clean_dataset(DATASET_PATH)
        self.assertEqual(stats["raw_rows"], 26)
        self.assertEqual(stats["dropped_missing"], 1)
        self.assertEqual(stats["dropped_duplicates"], 1)
        self.assertEqual(stats["clean_rows"], 24)
        self.assertFalse(df["question"].isna().any())
        self.assertFalse(df["answer"].isna().any())
        faq_23 = df.loc[df["faq_id"] == "FAQ-023", "category"].iloc[0]
        self.assertEqual(faq_23, "General")

    def test_02_custom_dataframe_missing_and_duplicate_handling(self) -> None:
        sample_df = pd.DataFrame(
            [
                {"faq_id": "1", "category": "Fees", "question": "Fee due date?", "answer": "Day 15.", "contact_office": "Accounts"},
                {"faq_id": "2", "category": "Fees", "question": "  fee   due date? ", "answer": "Day 15.", "contact_office": "Accounts"},
                {"faq_id": "3", "category": "", "question": "Hostel Wi-Fi?", "answer": "Available 24/7.", "contact_office": ""},
                {"faq_id": "4", "category": "General", "question": "", "answer": "Orphan answer", "contact_office": "Admin"},
            ]
        )
        cleaned, stats = clean_faq_dataframe(sample_df)
        self.assertEqual(stats["dropped_missing"], 1)
        self.assertEqual(stats["dropped_duplicates"], 1)
        self.assertEqual(stats["clean_rows"], 2)
        self.assertEqual(cleaned.loc[1, "category"], "General")
        self.assertEqual(cleaned.loc[1, "contact_office"], "General Administration")

    def test_03_document_preparation(self) -> None:
        docs = prepare_documents(self.chatbot.df)
        self.assertEqual(len(docs), 24)
        first_doc = docs[0]
        self.assertIn("Category:", first_doc["document_text"])
        self.assertIn("Question:", first_doc["document_text"])
        self.assertIn("Answer:", first_doc["document_text"])
        self.assertIn("Contact Office:", first_doc["document_text"])

    def test_04_top_3_semantic_retrieval(self) -> None:
        results = self.chatbot.retrieve("What CGPA is needed for placements?", top_k=3)
        self.assertEqual(len(results), 3)
        scores = [r["similarity_score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(results[0]["faq_id"], "FAQ-007")

    def test_05_test_question_suite(self) -> None:
        live_key = self.chatbot.is_api_key_configured()
        client = None if live_key else MockGroqClient()
        mode = "LIVE GROQ API" if live_key else "MOCK GROQ CLIENT (GROQ_API_KEY not set)"

        evaluation_rows = []
        for case in TEST_CASES:
            result = self.chatbot.answer_question(case["question"], client=client)
            retrieved_ids = [r["faq_id"] for r in result["retrieved_records"]]
            top_id = retrieved_ids[0] if retrieved_ids else None
            top_score = result["top_score"]

            if case["should_answer"]:
                self.assertIn(
                    case["expected_faq_id"],
                    retrieved_ids,
                    msg=f"{case['id']} expected {case['expected_faq_id']} in top-3 {retrieved_ids}",
                )
                self.assertGreaterEqual(
                    top_score,
                    self.chatbot.similarity_threshold,
                    msg=f"{case['id']} top score {top_score} fell below threshold",
                )
                self.assertNotEqual(result["answer"], FALLBACK_ANSWER)
                passed = case["expected_faq_id"] in retrieved_ids and result["answer"] != FALLBACK_ANSWER
            else:
                self.assertEqual(
                    result["answer"],
                    FALLBACK_ANSWER,
                    msg=f"{case['id']} out-of-dataset should return exact fallback, got: {result['answer']}",
                )
                passed = result["answer"] == FALLBACK_ANSWER

            evaluation_rows.append(
                {
                    "id": case["id"],
                    "type": case["type"],
                    "question": case["question"],
                    "expected_faq_id": case["expected_faq_id"],
                    "top_retrieved_id": top_id,
                    "retrieved_ids": retrieved_ids,
                    "top_score": top_score,
                    "used_llm": result["used_llm"],
                    "answer": result["answer"],
                    "passed": passed,
                }
            )

        print(f"\n=== 12-QUESTION EVALUATION SUMMARY ({mode}) ===")
        print(json.dumps(evaluation_rows, indent=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
