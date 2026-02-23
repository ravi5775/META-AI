import os
import numpy as np

try:
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.vector_stores.chroma import ChromaVectorStore
    import chromadb
    LLAMA_INDEX_AVAILABLE = True
except Exception:
    LLAMA_INDEX_AVAILABLE = False

if LLAMA_INDEX_AVAILABLE:
    class MockEmbedding(BaseEmbedding):
        def __init__(self, dim=384):
            super().__init__()
            self._dim = dim

        def _get_query_embedding(self, query):
            return np.random.rand(self._dim).tolist()

        async def _aget_query_embedding(self, query):
            return np.random.rand(self._dim).tolist()

        def _get_text_embedding(self, text):
            return np.random.rand(self._dim).tolist()

        def get_query_embedding(self, query):
            return np.random.rand(self._dim).tolist()

        def get_text_embedding(self, text):
            return np.random.rand(self._dim).tolist()

        def get_text_embeddings(self, texts):
            return [np.random.rand(self._dim).tolist() for _ in texts]

class MemoryManager:
    def __init__(self):
        self._use_llama = LLAMA_INDEX_AVAILABLE
        self._docs = []

        if self._use_llama:
            embed_model = MockEmbedding()
            client = chromadb.Client()
            collection = client.get_or_create_collection("meta_ai_memory")
            vector_store = ChromaVectorStore(collection)
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                embed_model=embed_model
            )
        else:
            self.index = None

    def ingest_documents(self, path="memory/documents"):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Memory documents folder not found: {path}")

        if self._use_llama:
            docs = SimpleDirectoryReader(path).load_data()
            self.index.insert_nodes(docs)
        else:
            for filename in os.listdir(path):
                full_path = os.path.join(path, filename)
                if os.path.isfile(full_path):
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        self._docs.append(f.read())

    def query(self, question):
        if self._use_llama and self.index is not None:
            query_engine = self.index.as_query_engine()
            response = query_engine.query(question)
            return str(response)
        # Simple fallback: return a short match from loaded docs
        if not self._docs:
            return "No memory documents loaded."
        q = question.lower()
        for doc in self._docs:
            if q in doc.lower():
                return doc[:800]
        return self._docs[0][:800]
