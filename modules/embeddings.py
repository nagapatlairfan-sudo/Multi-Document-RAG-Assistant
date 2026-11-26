from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts):
        """
        Convert text into numerical vectors.
        """

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings

    def generate_single_embedding(self, text):
        """
        Generate an embedding for a single text.
        """

        return self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )