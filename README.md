# PDF Chat AI

A Streamlit application that lets you upload one or more PDF documents, search their contents using semantic embeddings, and optionally generate grounded answers with a locally running Ollama language model.

## Features

- Upload and process multiple PDFs
- Extract text while preserving source page numbers
- Split documents into overlapping text passages
- Semantic retrieval using `all-MiniLM-L6-v2`
- Display the passages used to support each result
- Optional local answer generation through Ollama
- No paid API key required

## Requirements

- Python 3.10 or newer
- Internet connection for the first installation and embedding-model download
- Windows, macOS, or Linux

## Setup (Windows)

Open this folder in VS Code, then open **Terminal → New Terminal**.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app normally opens at `http://localhost:8501`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## How to use

1. Open the app in your browser.
2. Upload one or more text-based PDF files.
3. Click **Process documents**.
4. Ask a question in the chat box.
5. Expand the source cards to inspect the passages and page numbers.

## Optional: enable generated AI answers with Ollama

The default mode retrieves relevant passages. To generate natural-language answers locally:

1. Install Ollama from <https://ollama.com/>.
2. Start Ollama.
3. Download a model, for example:

   ```bash
   ollama pull llama3.2
   ```

4. In the app sidebar, choose **Generate an AI answer (Ollama)**.
5. Keep the URL as `http://localhost:11434` and use the model name you downloaded.

The language model receives only the retrieved document passages and the question. It is instructed to say when the documents do not contain enough information. Always verify important answers against the cited pages.

## Project structure

```text
pdf-chat-ai/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── sample_pdfs/
    └── .gitkeep
```

## Limitations

- Scanned/image-only PDFs need OCR; this version extracts selectable text.
- Tables and complex layouts may not be extracted in reading order.
- Semantic retrieval finds relevant passages; it does not guarantee factual correctness.
- The optional Ollama mode requires Ollama and a compatible local model to be installed separately.
- The embedding model is downloaded the first time the app runs.

## Suggested future improvements

- OCR support for scanned PDFs
- Downloadable chat history
- Conversation memory
- Better table extraction
- Tests and deployment
- User-selectable embedding models

## License

This project is provided for learning and portfolio use. Add a license file if you want to specify reuse permissions.
