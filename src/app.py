import os
from indexer import DocumentIndexer
from search_engine import SmartSearchEngine

def seed_mock_database():
    """Generates corporate technical logs to validate semantic performance."""
    return [
        {
            "doc_id": "DOC-001",
            "title": "Cloud Migration Guidelines",
            "text": "This policy handbook governs data storage migrations. All cloud system architectures must prioritize structured blobs partitioned via Azure Blob Container frameworks to optimize analytical pipelines."
        },
        {
            "doc_id": "DOC-002",
            "title": "Machine Learning Training Configurations",
            "text": "Deep neural ranking algorithms and recommendations use multi-task learning models. We use embedding structures to vector-map categorical user inputs and process loss using optimization configurations."
        },
        {
            "doc_id": "DOC-003",
            "title": "Security Access Management Protocols",
            "text": "Enterprise active directories handle authentication configurations. Passwords, cryptographic tokens, and API credentials must be rotated across automated environments every 90 days."
        }
    ]

def main():
    documents = seed_mock_database()
    
    # 1. Initialize and build index pipelines
    indexer = DocumentIndexer()
    indexer.build_index(documents)
    
    # 2. Bind Indexer to Search Engine Execution Core
    search_engine = SmartSearchEngine(indexer)
    
    # 3. Test Cases for Contextual/Semantic Queries
    # Example 1: Intent matching without matching exact keyword strings
    test_query_1 = "recommendation architectures using neural networks"
    print(f"\nSearching for: '{test_query_1}'")
    hits = search_engine.query(test_query_1, top_k=2)
    
    for rank, hit in enumerate(hits, start=1):
        print(f"Rank {rank} [{hit['doc_id']}] -> {hit['title']} (Confidence: {hit['retrieval_confidence_score']:.4f})")
        
    # Example 2: Access governance conceptual retrieval test
    test_query_2 = "credentials and rotation policies"
    print(f"\nSearching for: '{test_query_2}'")
    hits = search_engine.query(test_query_2, top_k=1)
    
    for rank, hit in enumerate(hits, start=1):
        print(f"Rank {rank} [{hit['doc_id']}] -> {hit['title']} (Confidence: {hit['retrieval_confidence_score']:.4f})")

if __name__ == "__main__":
    main()