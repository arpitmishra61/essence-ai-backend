from datetime import datetime, timedelta
from config import QUERY_CACHE_TTL_DAYS, SIMILARITY_THRESHOLD, query_cache, embeddings
from sklearn.metrics.pairwise import cosine_similarity


def get_cached_query_response(video_id, query):

    now = datetime.utcnow()
    video_cache = query_cache.get(video_id, {})

    expired_keys = [
        q
        for q, (_, ts, emb) in video_cache.items()
        if now - ts > timedelta(days=QUERY_CACHE_TTL_DAYS)
    ]
    for q in expired_keys:
        del video_cache[q]

    embedding_new_query = embeddings.embed_query(query)
    queries = list(video_cache.keys())
    embeddings_cached_query = [
        item[2] for item in video_cache.values()
    ]  # this will be already in embedding form
    similarity = []
    maxIndex = 0
    if len(embedding_new_query) > 0 and len(embeddings_cached_query) > 0:
        similarity = cosine_similarity([embedding_new_query], embeddings_cached_query)[
            0
        ]
        maxIndex = max(enumerate(similarity), key=lambda x: x[1])[0]

    if len(similarity) > 0 and similarity[maxIndex] >= SIMILARITY_THRESHOLD:
        return {
            "response": video_cache[queries[maxIndex]][0],
            "emb": embedding_new_query,
        }

    return {
        "response": None,
        "emb": embedding_new_query,
    }


def cache_query_response(video_id, query, response, emb):
    """Store the query → response mapping with timestamp"""
    now = datetime.utcnow()
    if video_id not in query_cache:

        query_cache[video_id] = {}
    query_cache[video_id][query] = (response, now, emb)
