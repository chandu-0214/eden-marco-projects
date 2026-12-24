from typing import Any, Callable

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore


def run_llm(
    query: str, source_id: str, progress: Callable[[str, str], None] | None = None
) -> dict[str, Any]:
    """Answer a question using only the documents from one ingestion."""
    report = progress or (lambda _title, _detail: None)
    load_dotenv()
    report("Preparing the agent", "Connecting to the language model and document index.")
    vector_store = PineconeVectorStore(
        index_name="rag-project",
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    )
    model = init_chat_model(
        "gpt-4o", temperature=0, max_tokens=2048, model_provider="openai"
    )

    @tool(response_format="content_and_artifact")
    def retrieve_documents(search_query: str):
        """Search the current website for passages relevant to a question."""
        report("Searching the website", f"Retrieval query: {search_query}")
        docs = vector_store.similarity_search(
            search_query, k=4, filter={"rag_session": source_id}
        )
        report(
            "Passages retrieved",
            f"Found {len(docs)} relevant passage{'s' if len(docs) != 1 else ''}.",
        )
        serialized = "\n\n".join(
            f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}"
            for doc in docs
        )
        return serialized, docs

    agent = create_agent(
        model,
        [retrieve_documents],
        system_prompt=(
            "Answer using only the documents returned by the retrieval tool. "
            "Always search for relevant information before answering. If the "
            "documents do not contain the answer, say you don't know. "
            "Cite the source URL for information you use."
        ),
    )
    report("Thinking through your question", "The agent is deciding what to look up.")
    answer = ""
    context_docs = []
    for update in agent.stream(
        {"messages": [HumanMessage(content=query)]}, stream_mode="updates"
    ):
        for result in update.values():
            for message in result.get("messages", []):
                if isinstance(message, ToolMessage):
                    if message.artifact:
                        context_docs.extend(message.artifact)
                    report("Reviewing the evidence", "The agent is reading the retrieved passages.")
                elif isinstance(message, AIMessage) and not message.tool_calls:
                    answer = message.text

    if not answer:
        raise RuntimeError("The agent finished without producing an answer.")
    return {
        "answer": answer,
        "context_docs": [
            {"source": doc.metadata.get("source", "Unknown"), "content": doc.page_content}
            for doc in context_docs
        ],
    }
