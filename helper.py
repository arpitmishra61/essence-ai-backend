from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import transcript_cache
from langchain_core.documents import Document


def get_transcript(id):
    url = f"https://www.youtube.com/watch?v={id}"
    loader = YoutubeLoader.from_youtube_url(url)
    transcript = loader.load()[0].page_content
    return transcript


def get_retriever(vectorstore):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 2,
            "lambda_mult": 0.5,
        },  # lambda_mult used to diversify the results 0 to 1 (diversification decreases)
    )

    return retriever


def split_transcript(transcript):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_text(transcript)
    return [Document(page_content=c) for c in chunks]


def get_collection_name(video_id):
    if video_id in transcript_cache:
        print("💾 Loading existing vectorstore for video", video_id)
        return transcript_cache[video_id]

    print("💾 creating new vectorstore for video", video_id)
    return f"video_{video_id}"
