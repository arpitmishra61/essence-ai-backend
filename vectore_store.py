import pickle
from helper import get_collection_name, get_transcript, split_transcript
from config import PERSIST_DIR, transcript_cache, embeddings, transcript_cache_FILE
from langchain_chroma import Chroma


def get_vectorstore_for_video(video_id):

    if video_id not in transcript_cache:
        transcript_text = get_transcript(video_id)
        docs = split_transcript(transcript_text)
        create_new_store(docs, video_id)

    # Load the vectorstore
    collection_name = get_collection_name(video_id)
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectorstore


def create_new_store(docs, video_id):
    collection_name = get_collection_name(video_id)
    Chroma.from_documents(
        docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=PERSIST_DIR,
    )
    transcript_cache[video_id] = collection_name
    with open(transcript_cache_FILE, "wb") as f:
        pickle.dump(transcript_cache, f)
    print("⚡ Created new vectorstore for video", video_id)
