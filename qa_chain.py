# qa_chain.py
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama

def get_llm(use_openai=True, model_name="gpt-3.5-turbo"):
    if use_openai:
        return ChatOpenAI(model=model_name, temperature=0)
    else:
        # Requires Ollama running locally: ollama run llama3.2
        return Ollama(model="llama3.2", temperature=0)

def build_prompt():
    template = """You are a helpful assistant that answers questions based strictly on the provided context. 
If the answer cannot be found in the context, say "I don't have enough information to answer that."
For every statement you make, cite the source using [Source: filename, page X] when available.

Context:
{context}

Question: {question}

Answer with citations:"""
    return ChatPromptTemplate.from_messages([("human", template)])

def format_docs_with_sources(docs):
    """Format retrieved documents into a single string with source metadata."""
    context_parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        context_parts.append(f"[Document {i+1}] Source: {source}, page {page}\n{doc.page_content}\n")
    return "\n".join(context_parts)