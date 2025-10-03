# app.py (minimal UI)
import os
from pathlib import Path
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI

# ====== CONFIG (edit here if needed) =========================================
PDF_FOLDER = os.getenv("PDF_FOLDER", "Soruce PATH")  # <— folder with PDFs
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MODEL_NAME = "gpt-3.5-turbo"   # change if you have a newer model enabled
# ============================================================================

st.set_page_config(page_title="Ask your PDFs", page_icon="📚")

# Key handling (no UI)
OPENAI_API_KEY = "API KEY" #Pass your key here
#OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("Missing OPENAI_API_KEY (set ~/.streamlit/secrets.toml or env var).")
    st.stop()

@st.cache_resource(show_spinner=True)
def build_faiss_index(folder: str, csize: int, coverlap: int):
    # Resolve folder
    folder = os.path.abspath(os.path.expandvars(os.path.expanduser(folder)))
    base = Path(folder)
    if not base.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")

    # Collect PDFs (recursive, handles .pdf and .PDF)
    pdf_paths = sorted(base.rglob("*.pdf")) + sorted(base.rglob("*.PDF"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in: {folder}")

    # Read & chunk
    docs = []
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=csize,
        chunk_overlap=coverlap,
        length_function=len,
    )

    for path in pdf_paths:
        try:
            reader = PdfReader(str(path))
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
            if not text.strip():
                continue
            for chunk in splitter.split_text(text):
                docs.append(Document(page_content=chunk, metadata={"source": path.name}))
        except Exception as e:
            # Silently skip unreadable PDFs
            pass

    if not docs:
        raise RuntimeError("No readable text extracted from PDFs.")

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vs = FAISS.from_documents(docs, embeddings)
    return vs

# Build index once (no controls shown)
with st.spinner("Indexing PDFs…"):
    vs = build_faiss_index(PDF_FOLDER, CHUNK_SIZE, CHUNK_OVERLAP)

# Minimal UI: one input + answer
question = st.text_input("Type your question and press Enter:")
if question:
    try:
        matches = vs.similarity_search(question, k=4)
        llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            temperature=0,
            max_tokens=1000,
            model_name=MODEL_NAME,
        )
        chain = load_qa_chain(llm, chain_type="stuff")
        answer = chain.run(input_documents=matches, question=question)
        st.write(answer)
    except Exception as e:
        st.error(str(e))
