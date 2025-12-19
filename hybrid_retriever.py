from rank_bm25 import BM25Okapi

class HybridRetriever:
    def __init__(self, documents, embedder, vector_db, k=5, alpha=0.5):
        self.documents = documents
        self.embedder = embedder
        self.vector_db = vector_db
        self.k = k
        self.alpha = alpha


        tokenized_docs = [doc.page_content.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)


    def get_relevant_documents(self, query):
        return self.hybrid_search(query, k=self.k)


    def dense_search(self, query, k):
        return self.vector_db.similarity_search_with_score(query, k=k)

    def sparse_search(self, query, k):
        tokens = query.split()
        scores = self.bm25.get_scores(tokens)
        top_idx = scores.argsort()[-k:][::-1]

        return [(self.documents[i], float(scores[i])) for i in top_idx]

    def hybrid_search(self, query, k):
        dense_results = self.dense_search(query, k)
        sparse_results = self.sparse_search(query, k)

        # similarity_search_with_score returns distanse where lesat dense is high
        dense_scores = {doc.page_content: float(1 - score) for doc, score in dense_results}
        sparse_scores = {doc.page_content: float(score) for doc, score in sparse_results}

        print(dense_results)
        print(sparse_results)

        all_docs = {}

        for doc, score in dense_results:
            all_docs[doc.page_content] = doc

        for doc, score in sparse_results:
            all_docs[doc.page_content] = doc


        merged = []

        for content, doc in all_docs.items():
            d = dense_scores.get(content, 0)
            s = sparse_scores.get(content, 0)
            final_score = self.alpha * d + (1 - self.alpha) * s
            merged.append((doc, final_score))

        merged.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in merged[:k]]