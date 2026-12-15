"""Wires all the components together into one ready-to-use agent.

This is the single entry point that main.py (CLI) and app.py (Streamlit)
both call. Each step is handled by its own small module.
"""


from hr_assistant import config
from hr_assistant.agent import create_hr_agent
from hr_assistant.document_loader import load_document
from hr_assistant.llm import get_llm
from hr_assistant.splitter import split_into_chunks
from hr_assistant.tools import create_search_tool
from hr_assistant.guardrails import REFUSAL_MESSAGE , check_input , check_output

from hr_assistant.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
    vector_store_exists,
)

from hr_assistant.tracing import check_langsmith_tracing

from hr_assistant.logger import get_logger
logger = get_logger(__name__)


# data ingestion

def build_vector_store_for_document(
    file_path: str = config.DATA_FILE_PATH,
    force_rebuild: bool = False,
):
    """Load + split + embed the document, reusing Pinecone vectors when available."""
    if not force_rebuild and vector_store_exists():
        print("Found existing vectors in Pinecone, reusing them.")
        logger.info("Pinecone namespace already contains vectors, reusing it")
        return load_vector_store()

    print("Building Pinecone vector store from scratch...")
    logger.info("Building Pinecone vector store from scratch")
    documents = load_document(file_path)
    chunks = split_into_chunks(documents)
    print(f"Loaded '{file_path}' and split it into {len(chunks)} chunks.")

    vector_store = build_vector_store(chunks)
    print("Pinecone vector store built successfully.")
    return vector_store
    
# data retreival    
    
def build_hr_assistant(
    file_path: str = config.DATA_FILE_PATH,
    force_rebuild: bool = False,
    top_k: int = config.TOP_K_RESULTS,
):
    """Build the full RAG agent, ready to answer questions."""
    logger.info("Building HR assistant...")
    config.check_api_keys()
    check_langsmith_tracing()

    vector_store = build_vector_store_for_document(file_path, force_rebuild=force_rebuild)
    retriever = get_retriever(vector_store, k=top_k)
    search_tool = create_search_tool(retriever)

    llm = get_llm()
    agent = create_hr_agent(llm, [search_tool])

    logger.info("HR assistant is ready to take questions")
    return agent


def ask(agent, question: str) -> str:
    """Ask the agent a question and
    return its final answer as plain text."""
    logger.info("User question: %s", question)
    
    # input guard - to get safe inputs 
    
    input_is_safe, _ = check_input(question)
    if not input_is_safe:
        return REFUSAL_MESSAGE
    
    response = agent.invoke({"messages": [{"role": "user", "content": question}]})
    answer = response["messages"][-1].content
    logger.info("Final answer: %s", answer)
    
    # output guard - to check if agent gives safe answer 
    output_is_safe, _ = check_output(answer)
    if not output_is_safe:
        return REFUSAL_MESSAGE
    
    
    return answer


def ask_with_details(agent, question: str, retriever=None) -> dict:
    """Ask the agent a question and return the answer along with
    guardrail status and optional retrieved policy chunks."""
    logger.info("User question (detailed): %s", question)

    input_is_safe, input_reason = check_input(question)
    if not input_is_safe:
        return {
            "answer": REFUSAL_MESSAGE,
            "blocked": True,
            "block_stage": "input",
            "block_reason": input_reason,
            "sources": [],
        }

    sources = []
    if retriever is not None:
        try:
            docs = retriever.invoke(question)
            sources = [doc.page_content for doc in docs]
        except Exception as exc:
            logger.warning("Failed to fetch preview sources: %s", exc)

    response = agent.invoke({"messages": [{"role": "user", "content": question}]})
    answer = response["messages"][-1].content
    logger.info("Final answer: %s", answer)

    output_is_safe, output_reason = check_output(answer)
    if not output_is_safe:
        return {
            "answer": REFUSAL_MESSAGE,
            "blocked": True,
            "block_stage": "output",
            "block_reason": output_reason,
            "sources": sources,
        }

    return {
        "answer": answer,
        "blocked": False,
        "block_stage": None,
        "block_reason": None,
        "sources": sources,
    }


