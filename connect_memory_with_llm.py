"""Command-line version of Medical Chatbot (Streamlit ke bina). Chalane ke liye: python connect_memory_with_llm.py"""
import os
import sys

from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint

try:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv())
except ImportError:
    pass

DB_FAISS_PATH = "vectorstore/db_faiss"
HUGGINGFACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"

CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""


def load_llm(huggingface_repo_id, hf_token):
    return HuggingFaceEndpoint(
        repo_id=huggingface_repo_id,
        temperature=0.5,
        huggingfacehub_api_token=hf_token,
        max_new_tokens=512,
    )


def set_custom_prompt(template):
    return PromptTemplate(template=template, input_variables=["context", "question"])


def main():
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        sys.exit("HF_TOKEN set nahi hai. `.env` mein HF_TOKEN=... likhein.")

    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

    qa_chain = RetrievalQA.from_chain_type(
        llm=load_llm(HUGGINGFACE_REPO_ID, hf_token),
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)},
    )

    print("Disclaimer: Yeh sirf educational jaankari hai, doctor ki salah ka vikalp nahi.")
    user_query = input("Write Query Here: ")
    response = qa_chain.invoke({"query": user_query})
    print("RESULT:", response["result"])
    for d in response["source_documents"]:
        print(f"- {os.path.basename(d.metadata.get('source', '?'))}, page {d.metadata.get('page', '?')}")


if __name__ == "__main__":
    main()
