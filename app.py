import streamlit as st
import os
import tempfile
from src.ingest import ingest_source
from src.chatbot import load_faiss_index, generate_response

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

st.title("🤖 RAG Chatbot (Gemini + FAISS)")
st.sidebar.header("Document Ingestion")
st.sidebar.markdown("Upload a PDF/TXT file or enter a Web URL to add to the knowledge base.")

# Input sources
source_type = st.sidebar.radio("Select Source Type", ["File Upload (PDF/TXT)", "Web URL"])

if source_type == "File Upload (PDF/TXT)":
    uploaded_file = st.sidebar.file_uploader("Upload a document", type=["pdf", "txt"])
    if st.sidebar.button("Process File") and uploaded_file:
        with st.spinner("Processing document..."):
            # Save uploaded file to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                ingest_source(tmp_file_path)
                st.sidebar.success("Document ingested successfully!")
            except ValueError as ve:
                st.sidebar.error(str(ve))
            except Exception as e:
                st.sidebar.error(f"Error: {e}")
            finally:
                os.remove(tmp_file_path)

elif source_type == "Web URL":
    url = st.sidebar.text_input("Enter Web URL")
    if st.sidebar.button("Process URL") and url:
        with st.spinner("Processing URL..."):
            try:
                ingest_source(url)
                st.sidebar.success("URL ingested successfully!")
            except ValueError as ve:
                st.sidebar.error(str(ve))
            except Exception as e:
                st.sidebar.error(f"Error: {e}")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question based on ingested documents...")

if query:
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Check if vector store exists
    if not os.path.exists("faiss_index") or not os.path.exists("faiss_index/index.faiss"):
        st.error("Knowledge base is empty. Please ingest a document first by using the sidebar.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    vector_store = load_faiss_index()
                    response = generate_response(query, vector_store)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"Error generating response: {e}")
