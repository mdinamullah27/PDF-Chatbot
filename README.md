# 🤖 PDF Chatbot RAG (Groq API + OCR)

A Streamlit-based chatbot that lets you upload scanned/photo PDFs and ask questions using **RAG (Retrieval-Augmented Generation)** with **Groq LLM API**.

## 🚀 Features
- Extracts text from scanned PDFs via **EasyOCR**
- Splits text into chunks (~150 words)
- Retrieves top-k relevant chunks using **TF-IDF**
- Uses **Groq LLM** to generate context-aware answers
- Simple UI with **Streamlit**

## ⚙️ Setup
```bash
git clone https://github.com/your-repo/pdf-rag-chatbot.git
cd pdf-rag-chatbot
pip install -r requirements.txt

streamlit run app.py
