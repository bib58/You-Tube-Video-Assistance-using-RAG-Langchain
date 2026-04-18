from flask import Flask, request, jsonify
from flask_cors import CORS
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import re

app = Flask(__name__)
CORS(app)

chain = None
video_title = ""

def extract_video_id(url_or_id: str) -> str:
    """Accept full YouTube URLs or bare IDs."""
    patterns = [
        r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for pat in patterns:
        m = re.search(pat, url_or_id.strip())
        if m:
            return m.group(1)
    raise ValueError("Could not extract a valid YouTube video ID.")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@app.route("/load", methods=["POST"])
def load_video():
    global chain, video_title

    data = request.json or {}
    raw = data.get("video_id", "").strip()
    api_key = data.get("api_key", "").strip()

    if not raw:
        return jsonify({"error": "video_id is required"}), 400
    if not api_key:
        return jsonify({"error": "Google API key is required"}), 400

    os.environ["GOOGLE_API_KEY"] = api_key

    try:
        video_id = extract_video_id(raw)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        transcript = " ".join(item.text for item in transcript_list)
    except TranscriptsDisabled:
        return jsonify({"error": "No captions available for this video."}), 400
    except Exception as e:
        return jsonify({"error": f"Transcript error: {str(e)}"}), 400

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = FAISS.from_documents(chunks, embeddings)
    except Exception as e:
        return jsonify({"error": f"Embedding error: {str(e)}"}), 500

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    prompt = PromptTemplate(
        template="""
            You are a helpful assistant.
            Answer ONLY from the provided transcript context.
            If the context is insufficient, just say you don't know.

            {context}
            Question: {question}
            """,
        input_variables=["context", "question"],
    )

    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    except Exception as e:
        return jsonify({"error": f"LLM init error: {str(e)}"}), 500

    chain = (
        RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    video_title = video_id
    return jsonify({"status": "ready", "chunks": len(chunks), "video_id": video_id})


@app.route("/chat", methods=["POST"])
def chat():
    global chain
    if chain is None:
        return jsonify({"error": "No video loaded. Please load a video first."}), 400

    data = request.json or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400

    try:
        answer = chain.invoke(question)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/status", methods=["GET"])
def status():
    return jsonify({"loaded": chain is not None, "video_id": video_title})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
