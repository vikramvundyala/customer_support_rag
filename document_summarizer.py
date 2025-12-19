class DocumentSummarizer:
    """
    Summarizes retrieved or repacked documents using various strategies.
    """

    def __init__(self, llm):
        self.llm = llm

    def query_focused(self, docs, query):
        """
        Summarize only the parts relevant to the user's query.
        """
        combined = "\n\n".join(d.page_content for d in docs)

        prompt = f"""
        Summarize the following context, focusing ONLY on information
        that helps answer the user question.

        Question: {query}

        Context:
        {combined}
        """

        return self.llm.invoke(prompt).content