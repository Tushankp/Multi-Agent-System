# Multi-Agent GenAI System with RAG

A Multi-Agent LLM-based system designed for intelligent task orchestration and high-accuracy information retrieval. This project leverages Retrieval-Augmented Generation (RAG) with hybrid search (FAISS + BM25) and specialized agents for modular and scalable problem-solving.

🚀 Features
🧠 Multi-Agent Architecture
Retriever Agent – fetches relevant documents
Planner Agent – breaks down complex queries
Executor Agent – generates responses
Critic Agent – validates and improves outputs
🔍 Hybrid Retrieval System
Semantic search using embeddings
Keyword-based search using BM25
Ensemble retrieval for better accuracy
📚 RAG (Retrieval-Augmented Generation)
Context-aware response generation
Improved factual accuracy
⚡ Optimized Performance
Fast similarity search with FAISS
Efficient embeddings using HuggingFace models
🌐 Interactive UI
Built with Streamlit for real-time querying
🏗️ Architecture
User Query
   ↓
Planner Agent
   ↓
Retriever Agent (FAISS + BM25)
   ↓
Executor Agent (LLM)
   ↓
Critic Agent (Validation / Re-ranking)
   ↓
Final Response
🛠️ Tech Stack
Language: Python
Frameworks: LangChain
Vector Store: FAISS
Retrieval: BM25 (rank_bm25)
Embeddings: HuggingFace Transformers
UI: Streamlit
📂 Project Structure
multi-agent-rag/
│── app.py
│── retriever.py
│── agents/
│   ├── planner.py
│   ├── executor.py
│   ├── critic.py
│── data/
│── requirements.txt
│── README.md
⚙️ Installation
# Clone repository
git clone https://github.com/your-username/multi-agent-rag.git

# Navigate to project
cd multi-agent-rag

# Create virtual environment
python -m venv venv

# Activate environment
venv\Scripts\activate   # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
▶️ Usage
streamlit run app.py
Open browser → http://localhost:8501
Enter your query and get AI-powered responses
📈 Improvements
Add memory-based agents
Integrate external APIs/tools
Enhance evaluation metrics
Deploy using Docker / Cloud
📊 Key Highlights
Hybrid retrieval improves answer accuracy
Modular agent design ensures scalability
Supports complex multi-step reasoning
🤝 Contributing

Contributions are welcome!
Feel free to fork the repo and submit a pull request.
