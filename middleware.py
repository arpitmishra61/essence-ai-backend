from langchain.agents.middleware import (
    dynamic_prompt,
    ModelRequest,
)

from helper import get_retriever


def get_prompt_middleware(store):

    @dynamic_prompt
    def rag_prompt(request: ModelRequest) -> str:
        query = request.messages[-1].content
        retriever = get_retriever(store)
        docs = retriever.invoke(query)  # Always retrieves
        context = "\n\n".join(doc.page_content for doc in docs)
        return f""" Use this context:
            {context}
            and answer this question {query}. Keep answer in 20-30 words
            """

    return rag_prompt
