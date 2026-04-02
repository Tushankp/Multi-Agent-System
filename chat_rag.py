# chat_rag.py
from langchain.memory import ConversationBufferMemory
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

def create_rag_chain(llm, retriever, prompt):
    """Build a complete RAG chain with history."""
    # Combine docs chain
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    # Retrieval chain
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
    return retrieval_chain

# To persist history per session, use a dictionary
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]