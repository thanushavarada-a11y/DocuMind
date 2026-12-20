# DocuMind

DocuMind is a production-style Retrieval-Augmented Generation (RAG) web application for querying PDF documents with grounded citations (source file name and page number). It uses FastAPI for the backend API, ChromaDB as a local persistent vector store, the Google Gemini API for both embeddings and answer generation (avoiding heavy local ML models and PyTorch), Streamlit for the user interface, and pytest for automated testing.

## Setup

1. **Create and activate a Python 3.11 virtual environment**

   On Windows (PowerShell):
   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Google Gemini API key:

   On Windows (PowerShell):
   ```powershell
   Copy-Item .env.example .env
   ```

   On macOS / Linux:
   ```bash
   cp .env.example .env
   ```

   Then open `.env` and replace `your_gemini_api_key_here` with your actual key.
