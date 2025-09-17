import easyocr
from pdf2image import convert_from_bytes
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'], gpu=False)

# Convert PDF to text
def pdf_to_text(file_bytes):
    text = ""
    try:
        images = convert_from_bytes(file_bytes)
        for img in images:
            result = reader.readtext(np.array(img), detail=0)
            page_text = " ".join(result)
            text += page_text + "\n"
    except Exception as e:
        print(f"OCR failed: {e}")
    return text

# Chunk text (~150 words)
def chunk_text(text, chunk_size=150):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk.strip()) > 20:
            chunks.append(chunk)
    return chunks

# Build TF-IDF
def build_tfidf(chunks):
    vectorizer = TfidfVectorizer().fit(chunks)
    tfidf_matrix = vectorizer.transform(chunks)
    return vectorizer, tfidf_matrix

# Retrieve top_k chunks for a query
def retrieve_chunks(query, vectorizer, tfidf_matrix, chunks, top_k=3):
    query_vec = vectorizer.transform([query])
    sims = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]
    results = [chunks[idx] for idx in top_idx if sims[idx] > 0]
    return results
