import os

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# .env file se keys load karo (agar python-dotenv installed hai). Pipenv ke bina bhi kaam karega.
try:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv())
except ImportError:
    pass

DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "meta-llama/llama-4-maverick-17b-128e-instruct")
HISTORY_TURNS = 3  # LLM ko pichhle kitne sawal-jawab yaad rakhne hain

DISCLAIMER = (
    "⚠️ **Disclaimer:** Yeh chatbot sirf educational jaankari deta hai (Gale Encyclopedia of Medicine par based). "
    "Yeh doctor ka vikalp nahi hai. Diagnosis ya ilaaj ke liye hamesha qualified doctor se milein. "
    "Emergency mein turant nazdeeki hospital jaayein ya apne desh ka emergency number (India: 112 / 108) dial karein."
)

ANSWER_PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer from the context, just say that you don't know. Don't make up an answer.
Don't provide anything outside the given context.
Reply in the same language the user asked in (English or English or Hindi).

Previous conversation (for reference only):
{history}

Context:
{context}

Question: {question}

Start the answer directly. No small talk please.""",
)

CONDENSE_PROMPT = PromptTemplate(
    input_variables=["history", "question"],
    template="""Given the conversation below and a follow-up question, rewrite the follow-up as a
standalone question that can be understood without the conversation. If it is already
standalone, return it unchanged. Return ONLY the question.

Conversation:
{history}

Follow-up question: {question}
Standalone question:""",
)


@st.cache_resource(show_spinner="Knowledge base load ho raha hai...")
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    # allow_dangerous_deserialization sirf isliye True hai kyunki index hamne khud banaya hai.
    # Kisi anjaan source ki index file kabhi load mat karna.
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)


@st.cache_resource
def get_llm(api_key: str):
    return ChatGroq(model_name=GROQ_MODEL, temperature=0.0, groq_api_key=api_key)


def format_history(messages, turns=HISTORY_TURNS):
    """Pichhle `turns` sawal-jawab ko text bana do (sources ke bina)."""
    recent = messages[-2 * turns:]
    lines = []
    for m in recent:
        who = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines) if lines else "(none)"


def answer_question(question, history_messages, vectorstore, llm):
    history = format_history(history_messages)

    # Follow-up sawal ko standalone sawal bana do taaki retrieval sahi chale.
    search_query = question
    if history_messages:
        search_query = llm.invoke(CONDENSE_PROMPT.format(history=history, question=question)).content.strip()

    docs = vectorstore.as_retriever(search_kwargs={"k": 3}).invoke(search_query)
    context = "\n\n".join(d.page_content for d in docs)
    result = llm.invoke(ANSWER_PROMPT.format(context=context, history=history, question=question)).content
    return result, docs


def render_sources(docs):
    with st.expander(f"📚 Sources ({len(docs)})"):
        for i, d in enumerate(docs, 1):
            page = d.metadata.get("page")
            page_txt = f"page {int(page) + 1}" if isinstance(page, (int, float)) else "page ?"
            src = os.path.basename(str(d.metadata.get("source", "unknown")))
            st.markdown(f"**{i}. {src} — {page_txt}**")
            st.caption(d.page_content.strip().replace("\n", " "))


def main():
    st.set_page_config(page_title="Medical Chatbot", page_icon="🩺")
    st.title("🩺 Medical Chatbot")

    with st.sidebar:
        st.markdown(DISCLAIMER)
        if st.button("🗑️ Chat clear karo"):
            st.session_state.messages = []
            st.rerun()
        st.caption(f"Model: `{GROQ_MODEL}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Purani chat dikhao (sources ke saath)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    prompt = st.chat_input("Apna medical sawal yahan likhein")
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY set nahi hai. `.env` file banakar usme `GROQ_API_KEY=...` likhein (README dekhein).")
        return
    if not os.path.exists(os.path.join(DB_FAISS_PATH, "index.faiss")):
        st.error("Vector store nahi mila. Pehle `python create_memory_for_llm.py` chalayein.")
        return

    history_before = list(st.session_state.messages)
    try:
        with st.chat_message("assistant"):
            with st.spinner("Soch raha hoon..."):
                result, docs = answer_question(prompt, history_before, get_vectorstore(), get_llm(api_key))
            st.markdown(result)
            render_sources(docs)
    except Exception as e:
        st.error(f"Error: {e}")
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": result, "sources": docs})


if __name__ == "__main__":
    main()
