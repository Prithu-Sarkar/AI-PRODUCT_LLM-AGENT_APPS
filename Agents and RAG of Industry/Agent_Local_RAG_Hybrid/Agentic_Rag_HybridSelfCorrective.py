
import streamlit as st
import os
import requests
from bs4 import BeautifulSoup
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import LanceDB
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import lancedb
from typing import List, Dict, Any

# --- Streamlit App Content ---

def app_content_main():
    st.set_page_config(page_title="Agentic Hybrid RAG with Self-Correction", layout="wide")
    st.title("Local Hybrid Search RAG with Self-Correction")

    # Sidebar for configuration
    st.sidebar.header("Configuration")
    ollama_model_name = st.sidebar.text_input("Ollama Model Name", "llama3", help="e.g., llama3, mistral, gemma:2b")
    embedding_model_name = st.sidebar.text_input("Ollama Embedding Model Name", "llama3", help="e.g., llama3, nomic-embed-text")

    # Initialize Ollama LLM and Embeddings
    llm = None
    embeddings = None
    try:
        # Check if Ollama server is running
        try:
            requests.get("http://localhost:11434", timeout=1)
        except requests.exceptions.ConnectionError:
            st.error("Ollama server is not running. Please ensure Ollama server is started before running the app. Try restarting the Colab runtime.")
            st.stop()

        llm = Ollama(model=ollama_model_name, temperature=0)
        embeddings = OllamaEmbeddings(model=embedding_model_name)
    except Exception as e:
        st.error(f"Error initializing Ollama: {e}. Make sure model '{ollama_model_name}' is pulled and Ollama is running.")
        st.stop()

    # LanceDB setup
    db_path = "./lancedb_rag_data"
    os.makedirs(db_path, exist_ok=True)
    client = lancedb.connect(db_path)
    table_name = "rag_documents"

    # Function to scrape and add to knowledge base
    def add_to_knowledge_base(url: str):
        st.info(f"Scraping content from {{url}}...")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status() # Raise an exception for bad status codes
            soup = BeautifulSoup(response.content, 'html.parser')
            text_content = soup.get_text(separator='\n', strip=True)

            if not text_content:
                st.warning("No readable text content found on the URL.")
                return

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs = text_splitter.create_documents([text_content])

            st.info(f"Splitting content into {{len(docs)}} chunks...")
            
            # Ensure embeddings are initialized before use
            if embeddings is None:
                st.error("Embedding model not initialized.")
                return

            if table_name not in client.table_names():
                vector_store = LanceDB.from_documents(docs, embeddings, connection=client, table_name=table_name)
            else:
                vector_store = LanceDB(connection=client, embedding=embeddings, table_name=table_name)
                vector_store.add_documents(docs)

            st.success(f"Successfully added content from {{url}} to knowledge base!")
            st.session_state.kb_urls.add(url)
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to access URL {{url}}: {{e}}")
        except Exception as e:
            st.error(f"An unexpected error occurred while processing {{url}}: {{e}}")

    # Initialize session state for knowledge base URLs
    if 'kb_urls' not in st.session_state:
        st.session_state.kb_urls = set()

    st.header("Knowledge Base Management")
    new_url = st.text_input("Enter URL to add to Knowledge Base (PDFs are not directly supported by this simple scraper):")
    if st.button("Add URL to Knowledge Base") and new_url:
        add_to_knowledge_base(new_url)

    st.subheader("Current Knowledge Base URLs:")
    if st.session_state.kb_urls:
        for url in st.session_state.kb_urls:
            st.write(f"- {{url}}")
    else:
        st.write("No URLs added yet.")

    # RAG Chain Definition
    st.header("Ask a Question")
    user_query = st.text_area("Your Question:", "What is the capital of France?")

    if st.button("Get Answer"):
        if not st.session_state.kb_urls:
            st.warning("Please add at least one URL to the knowledge base before asking a question.")
            st.stop()

        if table_name not in client.table_names():
            st.warning("Knowledge base is empty. Please add content first.")
            st.stop()

        # Ensure LLM and embeddings are initialized
        if llm is None or embeddings is None:
            st.error("Language model or embeddings not initialized. Please check Ollama setup.")
            st.stop()

        vector_store = LanceDB(connection=client, embedding=embeddings, table_name=table_name)
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})

        # Prompt for initial answer generation
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are an AI assistant. Use the following context to answer the user's question accurately and thoroughly."),
                ("human", "Context: {{context}}\n\nQuestion: {{question}}"),
            ]
        )

        # Prompt for self-correction, reranking, and confidence scoring
        self_correct_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", '''You are an expert AI assistant designed for self-correction, reranking, and confidence scoring.
                 Your task is to critically evaluate an initial answer given a user's question and relevant context.
                 
                 Perform the following steps:
                 1.  **Evaluate Accuracy & Completeness**: Check if the 'Initial Answer' correctly and fully addresses the 'User Question' based on the 'Context'.
                 2.  **Rerank & Prioritize**: If multiple pieces of information from the context are relevant, prioritize the most direct and crucial facts. Explicitly state if any context was highly relevant or less relevant.
                 3.  **Identify Gaps/Inaccuracies**: Point out any parts of the 'Initial Answer' that are incorrect, incomplete, or not supported by the 'Context'.
                 4.  **Refine Answer**: Provide a 'Refined Answer' that is more accurate, complete, and directly addresses the user's question, incorporating the best information from the context and prioritizing key facts.
                 5.  **Confidence Score**: Assign a 'Confidence Score' from 0 to 100 based on how certain you are about the 'Refined Answer' given the provided context.
                 6.  **Reflection**: Briefly explain your reasoning for the changes (or lack thereof) and the confidence score.
                 
                 Format your output as follows:
                 **Reflection:** <Your reflective thoughts on the initial answer, its accuracy, and how context was used.>
                 **Confidence Score:** <Score out of 100>%%
                 **Refined Answer:** <Your improved answer based on self-correction and reranking.>
                 
                 Strictly follow the output format. Ensure the refined answer is concise but comprehensive.'''),
                ("human", "User Question: {{question}}\n\nContext: {{context}}\n\nInitial Answer: {{initial_answer}}"),
            ]
        )

        with st.spinner("Searching and generating answer..."):
            # Step 1: Retrieve documents
            retrieved_docs = retriever.invoke(user_query)
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            st.subheader("Retrieved Context:")
            st.text(context)

            # Step 2: Generate initial answer
            initial_answer_chain = qa_prompt | llm | StrOutputParser()
            initial_answer = initial_answer_chain.invoke({"context": context, "question": user_query})
            st.subheader("Initial Answer:")
            st.write(initial_answer)

            # Step 3: Self-correction and refinement
            self_correct_chain = self_correct_prompt | llm | StrOutputParser()
            
            refined_output = self_correct_chain.invoke({
                "question": user_query,
                "context": context,
                "initial_answer": initial_answer
            })
            
            st.subheader("Self-Correction and Refinement:")
            st.markdown(refined_output)

app_content_main()
