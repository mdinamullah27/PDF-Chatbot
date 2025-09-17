import streamlit as st
from utils import pdf_to_text, chunk_text, build_tfidf, retrieve_chunks
from groq import Groq
from dotenv import load_dotenv
import os
import warnings

# Suppress warnings (CPU EasyOCR)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", ".*pin_memory.*")

st.set_page_config(page_title="PDF Chatbot RAG (Groq Chat API)", layout="wide")
st.title("🤖 PDF Chatbot (RAG + Groq Chat API)")

# Load Groq API key from .env
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = None
if api_key:
    client = Groq(api_key=api_key)
else:
    st.warning("Groq API key not found in .env file!")

# Initialize session state
if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = []
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "tfidf_matrix" not in st.session_state:
    st.session_state.tfidf_matrix = None
if "history" not in st.session_state:
    st.session_state.history = []

# PDF Upload (OCR runs only once)
uploaded = st.file_uploader("Upload scanned/photo PDF", type=["pdf"])
if uploaded and st.session_state.pdf_chunks == []:
    file_bytes = uploaded.read()
    with st.spinner("Extracting text via OCR..."):
        text = pdf_to_text(file_bytes)

    if not text.strip():
        st.warning("No text found. Make sure your PDF contains readable images.")
    else:
        chunks = chunk_text(text)
        vectorizer, tfidf_matrix = build_tfidf(chunks)

        # Store in session_state
        st.session_state.pdf_chunks = chunks
        st.session_state.vectorizer = vectorizer
        st.session_state.tfidf_matrix = tfidf_matrix
        st.success(f"PDF ingested! Total chunks: {len(chunks)}")

# Chat input
user_question = st.text_input("Ask a question about your PDF:")
top_k = st.number_input("Number of chunks to use as context", 1, 5, 3)

if st.button("Send") and user_question.strip():
    if not st.session_state.pdf_chunks:
        st.warning("Please upload a PDF first!")
    elif not client:
        st.warning("Groq client not initialized. Check your .env file.")
    else:
        # Retrieve top-k relevant chunks
        context_chunks = retrieve_chunks(
            user_question,
            st.session_state.vectorizer,
            st.session_state.tfidf_matrix,
            st.session_state.pdf_chunks,
            top_k
        )
        context_text = "\n\n".join(context_chunks)

        # Build messages for Groq Chat API
        messages = [
            {"role": "system", "content": "You are an expert assistant. Answer questions using the PDF context."},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {user_question}"}
        ]

        # Call Groq Chat API (no max_output_tokens)
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",  # replace with your model
                messages=messages,
                temperature=0.2
            )
            answer = response.choices[0].message.content.strip()
        except Exception as e:
            answer = f"Error calling Groq API: {e}"

        # Save to chat history
        st.session_state.history.append(("You", user_question))
        st.session_state.history.append(("Bot", answer))

# Display chat history
for speaker, msg in st.session_state.history:
    if speaker == "You":
        st.markdown(f"**{speaker}:** {msg}")
    else:
        st.markdown(f"**{speaker}:** {msg}")
