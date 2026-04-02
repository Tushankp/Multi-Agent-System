# app.py
import streamlit as st
import tempfile
import os
from document_processor import load_documents, split_documents
from retriever import create_hybrid_retriever, rerank_documents
from qa_chain import get_llm, build_prompt, format_docs_with_sources

st.set_page_config(page_title="Multi-Document AI Assistant", layout="wide")
st.title("📚 Multi-Document AI Assistant (Advanced RAG)")

# Sidebar for configuration
with st.sidebar:
    st.header("Settings")
    use_openai = st.radio("LLM Provider", ["OpenAI (API key)", "Local Ollama"], index=1)
    if use_openai == "OpenAI (API key)":
        openai_key = st.text_input("OpenAI API Key", type="password")
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
    else:
        st.info("Make sure Ollama is running locally with: `ollama run llama3.2`")
    
    st.header("Upload Documents")
    uploaded_files = st.file_uploader("Upload PDF, TXT, or MD files", 
                                      type=["pdf", "txt", "md"], 
                                      accept_multiple_files=True)
    
    process_button = st.button("Process Documents")

# Initialize session state for chat history and retriever
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None

# Document processing
if process_button and uploaded_files:
    with st.spinner("Processing documents..."):
        # Save uploaded files temporarily
        temp_paths = []
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_paths.append(tmp.name)
        
        # Load and split
        docs = load_documents(temp_paths)
        if not docs:
            st.error("No readable documents found.")
        else:
            split_docs = split_documents(docs, chunk_size=1000, chunk_overlap=200)
            # Create hybrid retriever
            hybrid_retriever, _ = create_hybrid_retriever(split_docs)
            st.session_state.retriever = hybrid_retriever
            # Cleanup temp files
            for p in temp_paths:
                os.unlink(p)
            st.success(f"Processed {len(uploaded_files)} files, created {len(split_docs)} chunks.")
            st.session_state.messages = []  # reset chat

# Chat interface
if st.session_state.retriever:
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # User input
    if prompt := st.chat_input("Ask a question about your documents"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # 1. Retrieve
                retrieved_docs = st.session_state.retriever.get_relevant_documents(prompt)
                # 2. Re-rank
                reranked_docs = rerank_documents(prompt, retrieved_docs, top_k=5)
                # 3. Format context
                context = format_docs_with_sources(reranked_docs)
                # 4. Generate answer
                llm = get_llm(use_openai=(use_openai=="OpenAI (API key)"))
                prompt_template = build_prompt()
                formatted_prompt = prompt_template.format(context=context, question=prompt)
                answer = llm.invoke(formatted_prompt)
                # Extract content if it's an AIMessage
                if hasattr(answer, 'content'):
                    answer = answer.content
                st.markdown(answer)
                
                # Optional: Show sources expander
                with st.expander("📄 Retrieved sources"):
                    for i, doc in enumerate(reranked_docs):
                        src = doc.metadata.get("source", "unknown")
                        page = doc.metadata.get("page", "N/A")
                        st.write(f"**Source {i+1}:** {src} (page {page})")
                        st.text(doc.page_content[:300] + "...")
                
                st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("👈 Please upload documents and click 'Process Documents' to start.")