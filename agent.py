from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI

from middleware import get_prompt_middleware
from tools import save_to_pdf, web_search
from vectore_store import get_vectorstore_for_video


# repo_id="zai-org/GLM-4.6",
def get_agent(video_id):
    llm = HuggingFaceEndpoint(
        repo_id="HuggingFaceH4/zephyr-7b-beta",
        task="text-generation",
        temperature=0.5,
    )

    checkpointer = MemorySaver()

    # model = ChatHuggingFace(llm=llm)
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
    vectorstore = get_vectorstore_for_video(video_id)
    PromptMiddleware = get_prompt_middleware(vectorstore)

    agent = create_agent(
        model=model,
        tools=[web_search, save_to_pdf],
        system_prompt="""You are a helpful assistant. You will be provided some youtube transcript as context.
        You need answer user questions on the basis of context provided.
         Keep the answer short like max in 50 words.
        if you don't find any data regarding the user question in the context, then only search on web using tools and tell that naswer is coming from internet.

        Output should be in HTML
        """,
        middleware=[
            PromptMiddleware,
            SummarizationMiddleware(
                model=model,
                max_tokens_before_summary=4000,
                messages_to_keep=20,
            ),
        ],
        checkpointer=checkpointer,  # Conversation memory
    )

    return agent
