"""RAG pipeline combining FAISS semantic retrieval with grounded Groq LLM responses."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from data_loader import load_and_clean_dataset, prepare_documents
from vector_store import DEFAULT_EMBEDDING_MODEL, FAISSVectorStore

FALLBACK_ANSWER = "I could not find this information in the provided dataset."
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEPRECATED_GROQ_MODELS = {"llama-3.1-8b-instant", "llama-3.3-70b-versatile"}
DEFAULT_SIMILARITY_THRESHOLD = 0.35
DEFAULT_TOP_K = 3

SYSTEM_PROMPT = f"""You are a strictly grounded College FAQ Assistant.
Your task is to answer the user's question using ONLY the retrieved FAQ records provided in the context.

Rules you MUST follow:
1. Base every part of your answer strictly on the retrieved FAQ records.
2. Do NOT use prior knowledge, outside facts, or assumptions.
3. Keep your answer clear, concise, and helpful.
4. If the retrieved records do not contain enough information to answer the user's question, respond with this exact sentence and nothing else:
{FALLBACK_ANSWER}"""


class CollegeRAGChatbot:
    """End-to-end Retrieval-Augmented Generation chatbot for college FAQs."""

    def __init__(
        self,
        csv_path: str | Path = "college_faq.csv",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        groq_model: str | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        top_k: int = DEFAULT_TOP_K,
        df: Any | None = None,
        cleaning_stats: dict[str, int] | None = None,
        documents: list[dict[str, Any]] | None = None,
        vector_store: FAISSVectorStore | None = None,
    ) -> None:
        """Load dataset, build FAISS index, and configure Groq settings.

        Args:
            csv_path: Path to the college FAQ CSV dataset.
            embedding_model: Sentence Transformer model name.
            groq_model: Groq chat model identifier. Defaults to GROQ_MODEL env var or DEFAULT_GROQ_MODEL.
            similarity_threshold: Minimum top cosine similarity score required to invoke the LLM.
            top_k: Number of top matching FAQ records to retrieve.
            df: Optional pre-loaded cleaned FAQ DataFrame.
            cleaning_stats: Optional pre-computed dataset cleaning statistics.
            documents: Optional pre-prepared searchable document list.
            vector_store: Optional pre-built FAISSVectorStore instance.
        """
        if not os.getenv("GROQ_API_KEY"):
            load_dotenv()

        self.csv_path = Path(csv_path)
        self.embedding_model = embedding_model
        configured_model = groq_model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        self.groq_model = (
            DEFAULT_GROQ_MODEL
            if configured_model in DEPRECATED_GROQ_MODELS
            else configured_model
        )
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

        if df is not None and cleaning_stats is not None:
            self.df = df
            self.cleaning_stats = cleaning_stats
        else:
            self.df, self.cleaning_stats = load_and_clean_dataset(self.csv_path)

        self.documents = documents if documents is not None else prepare_documents(self.df)

        if vector_store is not None:
            self.vector_store = vector_store
        else:
            self.vector_store = FAISSVectorStore(model_name=self.embedding_model)
            self.vector_store.build_index(self.documents)

    @staticmethod
    def is_api_key_configured() -> bool:
        """Check whether GROQ_API_KEY is present in environment variables."""
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            load_dotenv()
            api_key = os.getenv("GROQ_API_KEY", "").strip()
        return bool(api_key and api_key != "your_groq_api_key_here")

    def _get_groq_client(self) -> Groq:
        """Create a Groq client from environment variables."""
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY environment variable is not configured. "
                "Add GROQ_API_KEY to your .env file or shell environment."
            )
        return Groq(api_key=api_key)

    @staticmethod
    def _format_context(retrieved_records: list[dict[str, Any]]) -> str:
        """Format retrieved FAQ records into a structured context prompt."""
        blocks = []
        for record in retrieved_records:
            blocks.append(
                f"[Record {record['rank']} | ID: {record['faq_id']} | "
                f"Similarity: {record['similarity_score']:.4f}]\n"
                f"{record['document_text']}"
            )
        return "\n\n".join(blocks)

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve the top-k semantically similar FAQ records for a question."""
        k = top_k if top_k is not None else self.top_k
        return self.vector_store.search(question, top_k=k)

    def answer_question(
        self,
        question: str,
        similarity_threshold: float | None = None,
        groq_model: str | None = None,
        client: Any | None = None,
    ) -> dict[str, Any]:
        """Retrieve top-3 records and generate a strictly grounded answer.

        Args:
            question: User's input question.
            similarity_threshold: Optional override for minimum cosine similarity threshold.
            groq_model: Optional override for Groq model name.
            client: Optional Groq-compatible client (useful for testing).

        Returns:
            Dictionary containing answer, retrieved_records, top_score, grounded, and used_llm.
        """
        cleaned_question = question.strip()
        if not cleaned_question:
            return {
                "answer": FALLBACK_ANSWER,
                "retrieved_records": [],
                "top_score": 0.0,
                "grounded": False,
                "used_llm": False,
            }

        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        requested_model = groq_model or self.groq_model
        model_name = (
            DEFAULT_GROQ_MODEL
            if requested_model in DEPRECATED_GROQ_MODELS
            else requested_model
        )

        retrieved_records = self.retrieve(cleaned_question, top_k=self.top_k)
        top_score = retrieved_records[0]["similarity_score"] if retrieved_records else 0.0

        # Refuse out-of-dataset questions early when semantic similarity is too low.
        if not retrieved_records or top_score < threshold:
            return {
                "answer": FALLBACK_ANSWER,
                "retrieved_records": retrieved_records,
                "top_score": top_score,
                "grounded": False,
                "used_llm": False,
            }

        context_text = self._format_context(retrieved_records)
        user_prompt = (
            f"Retrieved FAQ Context:\n{context_text}\n\n"
            f"User Question: {cleaned_question}\n\n"
            "Provide a grounded answer based ONLY on the Retrieved FAQ Context above."
        )

        groq_client = client if client is not None else self._get_groq_client()
        completion = groq_client.chat.completions.create(
            model=model_name,
            temperature=0.0,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        raw_answer = (completion.choices[0].message.content or "").strip()
        if not raw_answer or FALLBACK_ANSWER.lower() in raw_answer.lower():
            return {
                "answer": FALLBACK_ANSWER,
                "retrieved_records": retrieved_records,
                "top_score": top_score,
                "grounded": False,
                "used_llm": True,
            }

        return {
            "answer": raw_answer,
            "retrieved_records": retrieved_records,
            "top_score": top_score,
            "grounded": True,
            "used_llm": True,
        }
