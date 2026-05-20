# Smart Document Retrieval Engine (Bi-Encoder Dense Semantic Search)

This repository contains an end-to-end implementation of an AI-powered **Smart Document Retrieval System** built using Python, Hugging Face `sentence-transformers`, and a high-performance `FAISS` vector search engine.

## 🧠 Technical Workflow Overview
Unlike standard lexical/keyword keyword algorithms (like BM25 or TF-IDF) that break down under synonym variances, this architecture uses semantic vector structures:
1. **Dense Representation Mapping:** Document structures are vectorized using a pre-trained `all-MiniLM-L6-v2` Bi-Encoder transformer.
2. **Inner Product Matrix Matching:** High-dimensional arrays are normalized to $L_2$ constraints, transforming basic inner product dot-products into ultra-fast Cosine Similarity indexing.
3. **Optimized Inference:** Employs low-latency FAISS spatial trees to pull and score relevant records within millisecond query barriers.

## 🚀 Installation & Local Execution
```bash
# 1. Build environment components
pip install -r requirements.txt

# 2. Initialize embedding extraction pipelines and run search benchmarks
python src/app.py
