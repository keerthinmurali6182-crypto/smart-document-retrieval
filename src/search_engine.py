import numpy as np
from indexer import DocumentIndexer

class SmartSearchEngine:
    def __init__(self, indexer: DocumentIndexer):
        self.indexer = indexer

    def query(self, search_string: str, top_k: int = 2, score_threshold: float = 0.35) -> list:
        """
        Performs vector search over the document indices and filters matches 
        falling below the accuracy confidence ceiling.
        """
        if self.indexer.index is None or not self.indexer.doc_map:
            raise ValueError("The search engine index is uninitialized. Run index construction first.")

        # Encode incoming query
        query_vector = self.indexer.get_query_embedding(search_string)
        
        # Search the FAISS index
        scores, indices = self.indexer.index.search(query_vector, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            # Filter matches failing the semantic accuracy bounds
            if idx != -1 and score >= score_threshold:
                matched_document = self.indexer.doc_map[idx].copy()
                matched_document['retrieval_confidence_score'] = float(score)
                results.append(matched_document)
                
        # Rank documents descending based on match quality metrics
        results.sort(key=lambda x: x['retrieval_confidence_score'], reverse=True)
        return results