#


# api.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import tempfile
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

# Use HuggingFace local embeddings (no API key needed)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from agents.chatbot_agent import get_agent_response

# -------------------------
# VECTOR DB SETUP
# -------------------------
VECTOR_DB_PATH = Path("db/chroma")
VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)  # create folder if not exists

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize vector DB, create if first time
vector_db = Chroma(
    persist_directory=str(VECTOR_DB_PATH), embedding_function=embedding_model
)

# -------------------------
# FASTAPI SETUP
# -------------------------
app = FastAPI(title="Dress Well Chatbot API")

# -------------------------
# CORS Setup (allow frontend requests)
# -------------------------
origins = ["http://localhost:8501", "http://127.0.0.1:8501"]  # Streamlit default port

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------
# Pydantic model for chat query
# -------------------------
class QueryRequest(BaseModel):
    query: str


# -------------------------
# Health check endpoint
# -------------------------
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Backend is running"}


# -------------------------
# File upload endpoint
# -------------------------
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Receives a file from the frontend and ingests it into the vector database.
    """
    try:
        ingest_file(file)
        return {
            "status": "success",
            "message": f"File '{file.filename}' uploaded and processed successfully.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------
# Chat query endpoint
# -------------------------
@app.post("/ask")
async def ask_agent(request: QueryRequest):
    """
    Receives a user query from the frontend, calls the agent,
    and returns the response.
    """
    try:
        # For now, dummy response
        print(request.query)
        # get_agent_response(request.query)
        response = get_agent_response(request.query)
        return {"answer": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------
# File ingestion function
# -------------------------
def ingest_file(file: UploadFile):
    """
    Accepts a file (pdf, txt, csv), splits into chunks, and stores embeddings in Chroma DB.
    """
    # Save file temporarily
    temp_path = Path(tempfile.gettempdir()) / file.filename
    with open(temp_path, "wb") as f:
        f.write(file.file.read())

    # Load content based on file type
    text_content = ""
    reader = PdfReader(str(temp_path))
    for page in reader.pages:
        text_content += page.extract_text() + "\n"

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text(text_content)

    # Add chunks to Chroma vector DB
    vector_db.add_texts(chunks)

    # Persist to disk
    vector_db.persist()
