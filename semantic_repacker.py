import numpy as np

class SemanticRepacker:
    def __init__(self, embedder):
        self.embedder = embedder

    def repack(self, docs):
        if not docs:
            return docs

        contents = [d.page_content for d in docs]
        embeddings = self.embedder.embed_documents(contents)

        emb_np = np.array(embeddings)
        centroid = emb_np.mean(axis=0)
        centroid_norm = np.linalg.norm(centroid)

        scored = []
        for doc, emb in zip(docs, embeddings):
            emb = np.array(emb)
            sim = np.dot(emb, centroid) / (np.linalg.norm(emb) * centroid_norm)
            scored.append((sim, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for sim, doc in scored]