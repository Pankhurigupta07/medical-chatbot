# 🩺 Medical RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers medical questions from the *Gale Encyclopedia of Medicine*. It retrieves the most relevant passages with FAISS and generates grounded answers with a Groq-hosted LLM, served through a Streamlit chat interface.

> ⚠️ **Disclaimer:** This project is for educational purposes only and is not a substitute for professional medical advice, diagnosis or treatment. In an emergency, contact your local emergency services.

## Features
- Answers strictly from the source document (no made-up answers)
- Conversational memory: understands follow-up questions
- Source citations (file and page number) with every answer
- Medical disclaimer and a "clear chat" button
- Configurable LLM via environment variables

## Tech Stack
LangChain · FAISS · HuggingFace Sentence-Transformers (`all-MiniLM-L6-v2`) · Groq (Llama 4) · Streamlit

## Architecture
```
PDF → chunks (500 chars, 50 overlap) → embeddings → FAISS index
Question → (follow-up rewrite) → top-3 retrieval → LLM → answer + sources
```

## Getting Started

**Prerequisites:** Python 3.12 and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Pankhurigupta07/medical-chatbot.git
cd medical-chatbot

pip install -r requirements.txt      # or: pipenv install && pipenv shell

cp .env.example .env                 # then add your GROQ_API_KEY
streamlit run app.py
```

The FAISS index in `vectorstore/` is already built. To rebuild it from the PDFs in `data/`:

```bash
python create_memory_for_llm.py
```

## Project Structure
| Path | Purpose |
|---|---|
| `app.py` | Streamlit chat application |
| `create_memory_for_llm.py` | Builds the FAISS vector store from PDFs |
| `connect_memory_with_llm.py` | Command-line version (Mistral via HuggingFace, needs `HF_TOKEN`) |
| `data/` | Source PDF(s) |
| `vectorstore/db_faiss/` | Prebuilt FAISS index |
| `.env.example` | Template for required environment variables |

## Configuration
| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Required for the Streamlit app |
| `GROQ_MODEL` | Optional, overrides the default Groq model |
| `HF_TOKEN` | Only for `connect_memory_with_llm.py` |

## Security Note
`FAISS.load_local(..., allow_dangerous_deserialization=True)` is used because the index is generated locally. Never load index files from untrusted sources, and never commit your `.env` file.
