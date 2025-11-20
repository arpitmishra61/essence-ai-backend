import os
import pickle
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------- CONFIG ----------------
PERSIST_DIR = "./chroma_video_cache"
transcript_cache_FILE = "transcript_cache.pkl"
QUERY_CACHE_TTL_DAYS = 7
SIMILARITY_THRESHOLD = 0.85

# ---------------- INITIALIZE ----------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Video ID → collection name
if os.path.exists(transcript_cache_FILE):
    with open(transcript_cache_FILE, "rb") as f:
        transcript_cache = pickle.load(f)
else:
    transcript_cache = {}

# Query semantic cache per video (in-memory)
query_cache = {}  # { video_id: { query_text: (response, timestamp) } }
