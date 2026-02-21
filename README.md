# RAG Chatbot (Google Gemini + FAISS)

A Retrieval-Augmented Generation (RAG) chatbot application built with LangChain, Google Gemini, and FAISS. This application allows users to ingest documents (PDFs, Text files) or Web URLs and interactively chat with their contents using a Streamlit interface.

## Prerequisites

- Python 3.9+
- A Google Gemini API Key

## Setup & Installation

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd RagBOT
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - On Windows:
     ```bash
     .\venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure Environment Variables**:
   Create a `.env` file in the root directory (if not already present) and add your Google Gemini API key:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```

## Usage

1. **Start the Application**:
   Ensure your virtual environment is activated, then run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. **Ingest Documents**:
   - Once the application opens in your browser, look at the sidebar on the left.
   - Choose to either upload a PDF/TXT file or entering a Web URL.
   - Click the "Process" button to embed the document into the local FAISS knowledge base.

3. **Start Chatting**:
   - After a document is successfully ingested, you can use the main chat interface to ask questions about the ingested content.
   - The chatbot uses Google Gemini under the hood to formulate answers based solely on the context provided by your documents.

## Project Structure

- `app.py`: The main Streamlit web application.
- `src/ingest.py`: Handles document loading, text chunking, embedding generation, and saving the FAISS index.
- `src/chatbot.py`: Contains the LangChain conversational retrieval chain and LLM initialization.
- `requirements.txt`: The required Python dependencies.
- `faiss_index/`: (Generated upon ingestion) Directory storing the local vector database.
- `.env`: Environment variables file.
