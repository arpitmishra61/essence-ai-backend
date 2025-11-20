from dotenv import load_dotenv
from agent import get_agent
from cache_helper import cache_query_response, get_cached_query_response

load_dotenv()


def answer_query(video_id="OYvlznJ4IZQ", query=""):

    cached = get_cached_query_response(video_id, query)
    response_cached = cached["response"]
    if response_cached:
        print("💾 Query cache hit")
        return response_cached

    agent = get_agent(video_id)

    response = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        {"configurable": {"thread_id": "conversation-1"}},
    )
    response = response["messages"][-1].content
    if response:
        cache_query_response(video_id, query, response, cached["emb"])
        return response


video_id = "OYvlznJ4IZQ"

# while True:
#     query = input("Ask your question:- ")
#     if query == "exit":
#         break
#     answer = answer_query(video_id, query)
#     print("answer", answer)
