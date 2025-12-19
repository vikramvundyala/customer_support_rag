class JudgeModel:
    """
    TRACe-style Judge Model for RAG evaluation.

    Metrics:
    - Context Relevance
    - Context Utilization
    - Completeness
    - Hallucination
    """

    def __init__(self, llm):
        self.llm = llm

    # ------------------------------------------------
    # Extract Relevant Text (Ri)
    # ------------------------------------------------
    def extract_relevant_text(self, query: str, doc_text: str) -> str:
        prompt = f"""
        Extract ONLY the parts of the document that are relevant
        to answering the question.

        Question:
        {query}

        Document:
        {doc_text}

        If no part of the document is relevant, return an empty string.
        """
        return self.llm.invoke(prompt).content.strip()

    # ------------------------------------------------
    # Extract Utilized Text (Ui)
    # ------------------------------------------------
    def extract_utilized_text(
            self,
            query: str,
            doc_text: str,
            answer: str
    ) -> str:
        prompt = f"""
        Given the question, document, and generated answer,
        extract ONLY the parts of the document that were actually
        used to produce the answer.

        Question:
        {query}

        Document:
        {doc_text}

        Answer:
        {answer}

        If the document was not used, return an empty string.
        """
        return self.llm.invoke(prompt).content.strip()

    # ------------------------------------------------
    # Token Overlap Length (Ri ∩ Ui)
    # ------------------------------------------------
    def overlap_length(self, text_a: str, text_b: str) -> int:
        if not text_a or not text_b:
            return 0

        tokens_a = set(text_a.split())
        tokens_b = set(text_b.split())

        return len(tokens_a & tokens_b)

    # ------------------------------------------------
    # Hallucination Rate
    # ------------------------------------------------
    def hallucination_rate(self, answer: str, utilized_text: str) -> float:
        answer_tokens = set(answer.split())
        utilized_tokens = set(utilized_text.split())

        if not answer_tokens:
            return 0.0

        hallucinated = answer_tokens - utilized_tokens
        return len(hallucinated) / len(answer_tokens)

    # ------------------------------------------------
    # Main Judge Function
    # ------------------------------------------------
    def judge(self, query: str, docs: list, answer: str) -> dict:
        """
        docs: List[Document] (retrieved / reranked / repacked docs)
        """

        total_context_len = 0
        total_relevant_len = 0
        total_utilized_len = 0
        total_overlap_len = 0

        utilized_chunks = []

        for doc in docs:
            doc_text = doc.page_content
            total_context_len += len(doc_text)

            # Ri
            Ri = self.extract_relevant_text(query, doc_text)
            if Ri:
                total_relevant_len += len(Ri.split())

            # Ui
            Ui = self.extract_utilized_text(query, doc_text, answer)
            if Ui:
                utilized_chunks.append(Ui)
                total_utilized_len += len(Ui.split())

            # Ri ∩ Ui
            if Ri and Ui:
                total_overlap_len += self.overlap_length(Ri, Ui)

        # -------------------------
        # Metrics
        # -------------------------

        relevance = (
            total_relevant_len / total_context_len
            if total_context_len > 0 else 0.0
        )

        utilization = (
            total_utilized_len / total_context_len
            if total_context_len > 0 else 0.0
        )

        completeness = (
            total_overlap_len / total_relevant_len
            if total_relevant_len > 0 else 0.0
        )

        utilized_text = " ".join(utilized_chunks)
        hallucination = self.hallucination_rate(answer, utilized_text)

        return {
            "context_relevance": round(relevance, 3),
            "context_utilization": round(utilization, 3),
            "completeness": round(completeness, 3),
            "hallucination": round(hallucination, 3)
        }