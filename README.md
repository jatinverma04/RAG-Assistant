# Document Q&A Assistant — RAG

A document-based question-answering application that uses Retrieval-Augmented Generation (RAG) to answer questions from PDF content.

> **Project note:** This is an adapted implementation based on [Hafiz Muneeb Ahmad's RAG-Project](https://github.com/HafizMuneebAhmad/RAG-Project). The original MIT license is retained. I configured the project locally, fixed setup and integration issues, connected a sample PDF, and tested document-based question answering and out-of-document rejection.

## Features

- PDF loading and text extraction
- Text chunking with overlapping segments
- Hugging Face sentence embeddings
- ChromaDB vector storage
- Hybrid retrieval using semantic search and BM25
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- LLM-based query transformation
- Groq-powered answer generation
- FastAPI backend with streaming endpoint
- Streamlit chat interface
- Prompt instructions to reject questions unsupported by the document

## Architecture

```text
PDF Document
     |
     v
PDF Loader
     |
     v
Text Chunking
     |
     v
Hugging Face Embeddings
     |
     v
ChromaDB Vector Store
     
User Question
     |
     v
Query Transformation
     |
     +-------------------+
     |                   |
     v                   v
Vector Search        BM25 Search
     |                   |
     +---------+---------+
               |
               v
       Reciprocal Rank Fusion
               |
               v
       Cross-Encoder Reranking
               |
               v
       Retrieved Context + Prompt
               |
               v
           Groq LLM
               |
               v
            Answer
               
Streamlit UI <----> FastAPI Backend
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| LLM | Groq |
| Orchestration | LangChain |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 |
| Result fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |

## Setup

### 1. Clone the repository

Replace the URL below with your own GitHub repository URL after publishing your project.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
LLM_MODEL=openai/gpt-oss-120b
CHROMA_DIR=./chroma_db
```

Get a Groq API key from [Groq Console](https://console.groq.com/keys).

Never commit your `.env` file or expose your API key.

### 5. Add a PDF document

Create a `data` folder in the project root and place your PDF inside it.

The current local configuration uses:

```text
data/OSIModel.pdf
```

The PDF is used as the knowledge source for question answering. Make sure you have permission to redistribute any document you publish.

## Run the application

### Start the FastAPI backend

```powershell
python main.py
```

Backend: `http://127.0.0.1:8000`

### Start the Streamlit frontend

Open a second terminal:

```powershell
.venv\Scripts\activate
streamlit run streamlit_app.py
```

Frontend: `http://localhost:8501`

## Testing

The application was manually tested with questions about:

- OSI model layers
- TCP three-way handshake
- Encapsulation and decapsulation
- Switches versus routers
- Questions outside the uploaded document

An out-of-document question was tested to verify that the prompt instructs the model not to answer from unsupported external knowledge.

These are manual functional checks, not a formal benchmark or a guarantee that hallucinations are eliminated.

## Screenshots

Add your own application screenshots in a `screenshots/` directory.

Suggested screenshots:

1. `screenshots/chat-interface.png` — Streamlit chat interface.
2. `screenshots/document-answer.png` — A question answered using the PDF.
3. `screenshots/out-of-context.png` — An unsupported question rejected.

Once added, embed them here:

```markdown
![Chat Interface](screenshots/chat-interface.png)

![Document Answer](screenshots/document-answer.png)

![Out-of-Context Rejection](screenshots/out-of-context.png)
```

The original MIT license and copyright notice are retained. See `LICENSE`.

