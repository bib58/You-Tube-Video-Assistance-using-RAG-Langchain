# TubeChat — YouTube RAG Chat App

Ask questions about any YouTube video using RAG (Retrieval-Augmented Generation) powered by Google Gemini.

---

## Architecture

```
backend/app.py (Flask)
├── YouTubeTranscriptAPI
├── LangChain (text splitter, prompt, chain)
├── HuggingFace Embeddings (all-MiniLM-L6-v2)
├── FAISS vector store
└── Google Gemini (gemini-2.5-flash)
```

---

## Setup & Run

### 1. Install backend dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the Flask server

```bash
python app.py
```

The server runs at `http://localhost:5000`.

### 3. Open the frontend

Simply open `index.html` in your browser.

---

## Usage

1. Enter your **Google API Key** (get one from https://aistudio.google.com)
2. Paste a **YouTube URL** or video ID
3. Click **Load & Index Video** — the backend fetches the transcript, chunks it, embeds it, and stores in FAISS
4. Ask questions in the chat!

---

## API Endpoints

| Method | Route    | Description                         |
|--------|----------|-------------------------------------|
| POST   | /load    | Load & index a video                |
| POST   | /chat    | Ask a question about the video      |
| GET    | /status  | Check if a video is currently loaded|
