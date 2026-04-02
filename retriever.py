# retriever.py

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder


def create_hybrid_retriever(split_docs, embedding_model_name="all-MiniLM-L6-v2"):
    """
    Creates an ensemble retriever combining FAISS (semantic) and BM25 (keyword).
    Returns: retriever object, vectorstore
    """

    # 1. Embeddings (local, free)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    # 2. FAISS (semantic search)
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    # 3. BM25 (keyword search) ✅ CORRECT USAGE
    bm25_retriever = BM25Retriever.from_documents(split_docs)
    bm25_retriever.k = 10  # top-k results

    # 4. Ensemble (hybrid search)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )

    return ensemble_retriever, vectorstore


# ---------------- RERANKER ---------------- #

def rerank_documents(query, docs, top_k=5):
    """
    Re-ranks documents using a cross-encoder model.
    """

    if not docs:
        return []

    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    pairs = [(query, doc.page_content) for doc in docs]
    scores = model.predict(pairs)

    # Sort by score (descending)
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in scored_docs[:top_k]]