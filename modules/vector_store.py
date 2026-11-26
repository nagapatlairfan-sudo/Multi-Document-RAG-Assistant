import faiss
import numpy as np
import pickle
import os


class VectorStore:

    def __init__(self, dimension=384):
        self.dimension = dimension

        self.index = faiss.IndexFlatIP(dimension)

        self.documents = []

    def add_documents(self, chunks, embeddings):
        """Store document embeddings and metadata."""

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match.")

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError("Invalid embedding dimensions.")

        if not chunks:
            return

        self.index.add(embeddings)

        self.documents.extend(chunks)

    def search(self, query_embedding, top_k=3):
        """Retrieve the most relevant document chunks."""

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Invalid query embedding dimensions.")

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            result = self.documents[index].copy()
            result["score"] = float(score)

            results.append(result)

        return results

    def save(self, folder="vector_db"):
        """Save FAISS index and document metadata."""

        os.makedirs(folder, exist_ok=True)

        faiss.write_index(
            self.index,
            os.path.join(folder, "faiss.index")
        )

        with open(
            os.path.join(folder, "documents.pkl"),
            "wb"
        ) as file:

            pickle.dump(self.documents, file)

    def load(self, folder="vector_db"):
        """Load saved FAISS index and metadata."""

        index_path = os.path.join(folder, "faiss.index")
        documents_path = os.path.join(folder, "documents.pkl")

        if not os.path.exists(index_path) or not os.path.exists(documents_path):
            raise FileNotFoundError("Saved vector database not found.")

        self.index = faiss.read_index(index_path)

        with open(documents_path, "rb") as file:
            self.documents = pickle.load(file)

        if self.index.d != self.dimension:
            raise ValueError("Saved index has incompatible dimensions.")

        if self.index.ntotal != len(self.documents):
            raise ValueError("Index and document metadata are inconsistent.")