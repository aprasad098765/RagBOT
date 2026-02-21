import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def get_conversational_chain():
    """Returns a LangChain retrieval chain for answering questions."""
    
    # Initialize LLM (using Gemini 2.5 Flash as default for fast responses)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    
    # Define prompt template
    prompt = ChatPromptTemplate.from_template("""
    Answer the following question based only on the provided context. If the answer is not in the context, say "I don't know the answer based on the context provided."
    
    <context>
    {context}
    </context>

    Question: {input}
    """)
    
    # Create the chain for combining documents
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    return document_chain

def load_faiss_index(persist_directory="faiss_index"):
    """Loads the FAISS index from the local directory."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.load_local(persist_directory, embeddings, allow_dangerous_deserialization=True)

def generate_response(query, vector_store):
    """Generates a response using the RAG pipeline."""
    # Retrieve relevant documents
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # Create the complete retrieval chain
    document_chain = get_conversational_chain()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    # Run the chain
    response = retrieval_chain.invoke({"input": query})
    return response["answer"]

if __name__ == "__main__":
    # Test the chatbot manually
    # db = load_faiss_index()
    # print(generate_response("What is the main topic of the document?", db))
    pass
