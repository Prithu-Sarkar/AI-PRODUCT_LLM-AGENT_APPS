
import streamlit as st
import os
import requests
from bs4 import BeautifulSoup
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import LanceDB
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# --- Streamlit UI Configuration ---
st.set_page_config(layout="wide", page_title="AI/ML/Data Science RAG with Self-Correction")
st.title("🧠 AI/ML/Data Science RAG with Self-Correction")

# --- Sidebar for API Key and Model Selection ---
with st.sidebar:
    st.header("Configuration")
    openai_api_key = st.text_input("OpenAI API Key", type="password")
    if not openai_api_key:
        st.warning("Please enter your OpenAI API key to proceed!")
        st.stop()
    os.environ["OPENAI_API_KEY"] = openai_api_key

    chat_model_name = st.selectbox("Select Chat Model", ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"], index=0)
    embedding_model_name = st.selectbox("Select Embedding Model", ["text-embedding-3-large", "text-embedding-3-small", "text-embedding-ada-002"], index=0)

    st.subheader("Knowledge Base")
    url_input = st.text_area("Enter URLs (one per line) to scrape:", height=150)
    process_urls_button = st.button("Process URLs and Build KB")

    st.markdown("---")
    st.caption("Built for AI/ML/Data Science enthusiasts.")

# --- Initialize LLM and Embeddings ---
llm = ChatOpenAI(model=chat_model_name, temperature=0, api_key=openai_api_key)
embeddings = OpenAIEmbeddings(model=embedding_model_name, api_key=openai_api_key)

# --- Document Processing Functions ---
@st.cache_resource
def get_vectorstore(docs):
    if not docs:
        return None
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    st.info(f"Created {len(splits)} document chunks.")
    db = LanceDB.from_documents(splits, embeddings)
    return db

def scrape_url(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        soup = BeautifulSoup(response.text, 'html.parser')
        # Extract relevant text, focusing on main content
        for script_or_style in soup(['script', 'style', 'header', 'footer', 'nav', 'aside']):
            script_or_style.decompose()
        text = soup.get_text()
        # Clean up excessive whitespace
        text = ' '.join(text.split())
        return {"page_content": text, "metadata": {"source": url}}
    except requests.exceptions.RequestException as e:
        st.error(f"Error scraping {url}: {e}")
        return None

# --- Knowledge Base Ingestion ---
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None

if process_urls_button and url_input:
    urls = [url.strip() for url in url_input.split('\n') if url.strip()]
    if urls:
        st.info(f"Scraping {len(urls)} URLs...")
        docs = []
        for url in urls:
            scraped_data = scrape_url(url)
            if scraped_data:
                docs.append(Document(**scraped_data))
        if docs:
            with st.spinner("Building vector database..."):
                st.session_state.vectorstore = get_vectorstore(docs)
            st.success("Knowledge base built successfully!")
        else:
            st.warning("No valid content was scraped from the provided URLs.")
    else:
        st.warning("Please enter at least one URL.")

# --- RAG Pipeline with Self-Correction ---

# Initial Answer Generation Prompt - Focused on AI/ML/Data Science
initial_answer_template = """
You are an expert AI/ML/Data Science assistant. Your task is to answer the user's question based *only* on the provided context.
If the context does not contain enough information to answer the question, state that you cannot answer from the given context.
Your answer should be concise, professional, and directly address the user's query about AI/ML/Data Science concepts, algorithms, tools, or research.

Context: {context}
Question: {question}

AI/ML/Data Science Answer:
"""
initial_answer_prompt = ChatPromptTemplate.from_template(initial_answer_template)

# Self-Correction Prompt - Focused on AI/ML/Data Science context
self_correction_template = """
You are a meticulous AI/ML/Data Science expert performing a self-correction step for a RAG system.
You are given an original question, the retrieved context, and an initial answer.
Your task is to critically evaluate the initial answer against the original question and the provided context.

Critique your initial answer for:
1.  **Accuracy**: Does it accurately reflect the information in the context regarding AI/ML/Data Science topics?
2.  **Completeness**: Does it fully address all parts of the question, given the context?
3.  **Relevance**: Is all information in the answer directly relevant to the question and context?
4.  **Grounding**: Is every statement in the answer directly supported by the context?

If the initial answer is perfect and fully grounded in the context, state 'No correction needed' and explain why.
If there are inaccuracies, omissions, or ungrounded statements, provide a corrected and improved answer.
Also, provide a confidence score (0-100%) for the *refined* answer based on how well it addresses the question using *only* the provided context.

Original Question: {question}
Retrieved Context: {context}
Initial Answer: {initial_answer}

Refinement Process:
Critique:
Refined AI/ML/Data Science Answer:
Confidence Score (0-100%):
"""
self_correction_prompt = ChatPromptTemplate.from_template(self_correction_template)

# RAG Chain components
def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

rag_chain = (
    {"context": lambda x: x["retriever"].invoke(x["question"]) | RunnableLambda(format_docs),
     "question": RunnablePassthrough(),
     "retriever": lambda x: st.session_state.vectorstore.as_retriever() if st.session_state.vectorstore else []}
)

initial_answer_chain = initial_answer_prompt | llm | StrOutputParser()

full_rag_chain = (
    rag_chain
    | RunnablePassthrough.assign(initial_answer=initial_answer_chain)
    | self_correction_prompt
    | llm
    | StrOutputParser()
)

# --- Main Application Logic ---
st.subheader("Ask an AI/ML/Data Science Question")

with st.form("qa_form"):
    user_query = st.text_input("Your question about AI/ML/Data Science:")
    submit_query_button = st.form_submit_button("Get AI/ML/Data Science Answer")

if submit_query_button and user_query and openai_api_key:
    if st.session_state.vectorstore is None:
        st.warning("Please process URLs to build the knowledge base first.")
    else:
        with st.spinner("Generating AI/ML/Data Science answer with self-correction..."):
            # Get retrieved documents first for display
            retriever = st.session_state.vectorstore.as_retriever()
            retrieved_docs = retriever.invoke(user_query)
            context = format_docs(retrieved_docs)

            # Generate initial answer
            initial_answer = initial_answer_chain.invoke({"context": context, "question": user_query})

            # Apply self-correction
            full_response = full_rag_chain.invoke({
                "question": user_query,
                "context": context,
                "initial_answer": initial_answer,
                "retriever": retriever
            })

            # Parse self-correction output
            refined_answer = "No refined answer found." # Default if parsing fails
            confidence_score = "N/A"
            reflection = "No reflection provided."

            try:
                reflection_start = full_response.find("Critique:")
                refined_answer_start = full_response.find("Refined AI/ML/Data Science Answer:")
                confidence_start = full_response.find("Confidence Score (0-100%):")

                if reflection_start != -1 and refined_answer_start != -1:
                    reflection = full_response[reflection_start + len("Critique:"):refined_answer_start].strip()
                if refined_answer_start != -1 and confidence_start != -1:
                    refined_answer = full_response[refined_answer_start + len("Refined AI/ML/Data Science Answer:"):confidence_start].strip()
                elif refined_answer_start != -1:
                     refined_answer = full_response[refined_answer_start + len("Refined AI/ML/Data Science Answer:"):].strip()
                if confidence_start != -1:
                    confidence_score_str = full_response[confidence_start + len("Confidence Score (0-100%):"):].strip()
                    if confidence_score_str.endswith('%'):
                        confidence_score = confidence_score_str
                    else:
                        confidence_score = confidence_score_str + '%'
                
                # If the initial answer was deemed perfect
                if "No correction needed" in reflection:
                    refined_answer = initial_answer
                    confidence_score = "100%" # Assuming high confidence if no correction was needed

            except Exception as e:
                st.warning(f"Could not fully parse self-correction output: {e}")
                st.text_area("Raw LLM Response", full_response, height=200)


            st.subheader("Query Results")
            st.markdown("**Original Question:**")
            st.write(user_query)

            st.markdown("**Initial Answer:**")
            st.info(initial_answer)

            st.markdown("**Retrieved Context:**")
            with st.expander("Click to see context"):
                for i, doc in enumerate(retrieved_docs):
                    st.write(f"**Source {i+1}:** {doc.metadata.get('source', 'N/A')}")
                    st.text(doc.page_content)
                    st.markdown("---")

            st.markdown("**Self-Reflection:**")
            st.write(reflection)

            st.markdown("**Refined Answer:**")
            st.success(refined_answer)

            st.markdown(f"**Confidence Score:** {confidence_score}")
