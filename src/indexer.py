import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import json
import os

class DocumentIndexer:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initializes the Bi-Encoder transformer network."""
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.doc_map = {}

    def build_index(self, documents: list):
        """
        Extracts document texts, encodes them into high-dimensional vector space,
        and provisions a normalized FAISS similarity matrix index.
        """
        print(f"Vectorizing {len(documents)} corpus documents...")
        
        # Extract text payloads and map database indices
        texts = [doc['text'] for doc in documents]
        self.doc_map = {i: doc for i, doc in enumerate(documents)}
        
        # Generate semantic embeddings
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # L2 Normalize embeddings to enable dot product calculation to behave as Cosine Similarity
        faiss.normalize_L2(embeddings)
        
        # Instantiate a FAISS index matching the vector dimension sizes
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        
        print("FAISS semantic vector index successfully constructed.")
        return self.index

    def get_query_embedding(self, query: str) -> np.ndarray:
        """Transforms an incoming raw text search string into a normalized query vector."""
        query_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)
        return query_emb