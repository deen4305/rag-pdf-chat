# RAG PDF Chat Application

Built by **R Shahabuddin** | Doneswari Technologies LLP Internship Project

## 🚀 What it does
Upload any PDF and chat with it using AI! Built using RAG (Retrieval Augmented Generation).

## 🛠️ Tech Stack
- **FastAPI** - Backend framework
- **LangChain** - RAG pipeline
- **FAISS** - Vector database
- **OpenAI** - Embeddings + LLM
- **PyPDF** - PDF processing

## ⚙️ Setup Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your OpenAI API key
Edit `.env` file:
```
OPENAI_API_KEY=your_key_here
```

### 3. Run the app
```bash
python main.py
```

### 4. Open browser
```
http://localhost:8000
```

## 📁 Project Structure
```
rag_pdf_chat/
├── main.py          # FastAPI app
├── rag_engine.py    # RAG logic
├── templates/
│   └── index.html   # Frontend UI
├── requirements.txt
├── .env
└── README.md
```

## 🔧 How RAG works
1. PDF uploaded → split into chunks
2. Chunks converted to embeddings using OpenAI
3. Stored in FAISS vector database
4. User asks question → similar chunks retrieved
5. LLM generates answer using retrieved context
