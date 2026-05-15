import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
import tempfile
import os
import sqlite3
from langchain_community.embeddings import OllamaEmbeddings

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon="🤖",
    layout="wide"
)
# ---------------- DATABASE ----------------
conn = sqlite3.connect("rag_chat.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS chats(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT,
    answer TEXT
)
""")

conn.commit()
# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.stApp {
    background-color: #212121;
    color: white;
}

.block-container {
    padding-top: 1rem;
}

section[data-testid="stSidebar"] {
    background-color: #171717;
    border-right: 1px solid #2f2f2f;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: white;
    margin-bottom: 10px;
}

.sub-text {
    text-align: center;
    color: #9ca3af;
    margin-bottom: 30px;
}

.upload-box {
    background: #2a2a2a;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #3f3f46;
}

.user-msg {
    background: #2563eb;
    padding: 14px;
    border-radius: 16px;
    margin-bottom: 12px;
    width: fit-content;
    max-width: 75%;
    margin-left: auto;
    color: white;
}

.bot-msg {
    background: #303030;
    padding: 14px;
    border-radius: 16px;
    margin-bottom: 12px;
    width: fit-content;
    max-width: 75%;
    color: white;
}

.stChatInput textarea {
    background-color: #2a2a2a !important;
    color: white !important;
    border-radius: 16px !important;
    border: 1px solid #404040 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.title("🤖 RAG AI")

    st.markdown("---")

    st.subheader("📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose PDF File",
        type=["pdf"]
    )

    if uploaded_file:

        with st.spinner("Processing PDF..."):

            # Save temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(uploaded_file.read())
                temp_path = tmp_file.name

            # Load PDF
            loader = PyPDFLoader(temp_path)
            docs = loader.load()

            # Split text
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            split_docs = splitter.split_documents(docs)

            # Embeddings
            embeddings = OllamaEmbeddings(model="mistral")

            # Vector DB
            vectorstore = Chroma.from_documents(
                split_docs,
                embeddings
            )

            # LLM
            llm = Ollama(model="mistral")

            # QA Chain
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=vectorstore.as_retriever()
            )

            st.session_state.qa_chain = qa_chain

            st.success("PDF Uploaded Successfully ✅")

            # Delete temp file
            os.remove(temp_path)

    st.markdown("---")

    st.write("### Features")
    st.write("✅ Upload PDF")
    st.write("✅ AI Chat")
    st.write("✅ RAG System")
    st.write("✅ Answers from Document")

# ---------------- MAIN PAGE ----------------
st.markdown(
    '<div class="main-title">🤖 RAG AI Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-text">Upload a PDF and ask questions from the document</div>',
    unsafe_allow_html=True
)

# ---------------- DISPLAY CHAT ----------------
for msg in st.session_state.messages:

    if msg["role"] == "user":

        st.markdown(f'''
        <div class="user-msg">
        👤 {msg["content"]}
        </div>
        ''', unsafe_allow_html=True)

    else:

        st.markdown(f'''
        <div class="bot-msg">
        🤖 {msg["content"]}
        </div>
        ''', unsafe_allow_html=True)

# ---------------- CHAT INPUT ----------------
question = st.chat_input("Ask question from uploaded PDF...")

if question:

    if st.session_state.qa_chain is None:

        st.error("Please upload a PDF first")

    else:

        # User message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.spinner("Thinking..."):

            result = st.session_state.qa_chain.invoke(question)

            answer = result["result"]

        # Bot message
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        # Save to DB
        cursor.execute(
            "INSERT INTO chats(question, answer) VALUES(?, ?)",
            (question, answer)
        )

        conn.commit()

        st.rerun()
