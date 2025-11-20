from fpdf import FPDF
from langchain_community.tools import DuckDuckGoSearchRun, tool


@tool(
    "web_search",
    description="Searches the web for recent, factual, or real-time information. Useful for retrieving current events, verifying facts, looking up people, companies, places, products, or anything that requires up-to-date or external knowledge.",
)
def web_search(query: str, runtime) -> str:
    print("Web Search....")
    writer = runtime.stream_writer
    writer(f"Looking up data for data on web")
    search = DuckDuckGoSearchRun()
    return search.invoke(query)


@tool("save_to_pdf", return_direct=True)
def save_to_pdf(content: str) -> str:
    """
    Use this tool to save content as pdf if only user asks. Saves the provided content into a PDF file and returns the file path.
    """
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", size=14)

    # Split content into lines to avoid long-line overflow
    for line in content.split("\n"):
        pdf.multi_cell(0, 10, line)

    file_path = "conversation_output.pdf"
    pdf.output(file_path)

    return f"PDF saved as {file_path}"
