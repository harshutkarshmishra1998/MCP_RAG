"""
=================================================
MCP-NATIVE LANGGRAPH RAG SYSTEM
=================================================

This application exposes a RAG system as an MCP server.

Core properties:
- LangGraph is used ONLY for orchestration
- Vector DB + Memory are exposed as MCP tools
- No hardcoded "run()" logic
- Any MCP client can drive the agent

This file can be reused across projects.
"""

# =================================================
# 1. Imports & Environment Setup
# =================================================

import api_keys
import json
import sys
from typing import Annotated, Sequence, TypedDict

from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq

from langchain_core.messages import BaseMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# =================================================
# 2. Vector Store Builder (Reusable Utility)
# =================================================

def build_vectorstore(urls: list[str]) -> FAISS:
    """
    Builds a FAISS vector store from a list of URLs.
    This is project-agnostic and reusable.
    """
    docs = []

    for url in urls:
        loaded = WebBaseLoader(url, continue_on_failure=True).load()
        for d in loaded:
            text = (d.page_content or "").strip()
            if text and "Redirecting" not in text:
                docs.append(d)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )

    chunks = splitter.split_documents(docs)

    return FAISS.from_documents(
        chunks,
        OpenAIEmbeddings(),
    )


# =================================================
# 3. Knowledge Stores (Vector + Memory)
# =================================================

VECTORSTORE = build_vectorstore([
    "https://docs.langchain.com/oss/python/langgraph/overview",
    "https://docs.langchain.com/oss/python/langgraph/workflows-agents",
])

# Durable MCP memory (vector-based)
MEMORY_STORE = FAISS.from_texts(
    texts=["__init__"],  # seed for embedding dimension
    embedding=OpenAIEmbeddings(),
)


# =================================================
# 4. LangGraph State Definition
# =================================================

class AgentState(TypedDict):
    """
    Shared state across the LangGraph.
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    vector_context: str
    memory_context: str
    answer: str


# =================================================
# 5. LLM
# =================================================

LLM = ChatGroq(model="qwen/qwen3-32b")


# =================================================
# 6. MCP Tool Implementations
# =================================================

def vector_search(query: str) -> str:
    """
    MCP Tool: Semantic retrieval from documentation.
    """
    retriever = VECTORSTORE.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)


def memory_read(_: str) -> str:
    """
    MCP Tool: Read durable memory.
    """
    if MEMORY_STORE.index.ntotal <= 1:
        return ""

    retriever = MEMORY_STORE.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke("knowledge")

    return "\n\n".join(
        d.page_content for d in docs
        if d.page_content != "__init__"
    )


def memory_write(text: str) -> str:
    """
    MCP Tool: Write durable memory.
    """
    if text.strip():
        MEMORY_STORE.add_texts([text.strip()])
        return "Memory stored"
    return "No memory written"


# =================================================
# 7. LangGraph Nodes (Agent Logic)
# =================================================

def retrieve_node(state: AgentState):
    """
    Retrieves vector and memory context using MCP tools.
    """
    question = state["messages"][0].content

    return {
        "vector_context": vector_search(question), #type: ignore
        "memory_context": memory_read(question), #type: ignore
    }


def answer_node(state: AgentState):
    """
    Generates an answer grounded in retrieved context.
    """
    prompt = PromptTemplate(
        template="""
Answer the question using ONLY the information below.

Documentation Context:
{docs}

Memory Context:
{memory}

Question:
{question}

Answer:
""",
        input_variables=["docs", "memory", "question"],
    )

    answer = (prompt | LLM | StrOutputParser()).invoke({
        "docs": state["vector_context"],
        "memory": state["memory_context"],
        "question": state["messages"][0].content,
    })

    return {"answer": answer}


def learn_node(state: AgentState):
    """
    Extracts durable knowledge and persists it via MCP memory.
    """
    prompt = PromptTemplate(
        template="""
Extract durable, reusable knowledge from the answer.

Rules:
- No conversational tone
- No question-specific phrasing
- Only stable facts

Answer:
{answer}
""",
        input_variables=["answer"],
    )

    memory = (prompt | LLM | StrOutputParser()).invoke({
        "answer": state["answer"]
    })

    memory_write(memory)
    return {}


# =================================================
# 8. Build LangGraph Workflow
# =================================================

workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("answer_node", answer_node)
workflow.add_node("learn", learn_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "answer_node")
workflow.add_edge("answer_node", "learn")
workflow.add_edge("learn", END)

graph = workflow.compile()


# =================================================
# 9. MCP SERVER IMPLEMENTATION
# =================================================

MCP_TOOLS = {
    "vector_search": vector_search,
    "memory_read": memory_read,
    "memory_write": memory_write,
}

def handle_mcp_request(request: dict) -> dict:
    """
    MCP-compliant JSON-RPC handler.
    """
    method = request.get("method")
    params = request.get("params", {})

    if method == "tools/list":
        return {
            "tools": [
                {"name": name, "description": tool.__doc__}
                for name, tool in MCP_TOOLS.items()
            ]
        }

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", "")

        if name not in MCP_TOOLS:
            return {"error": f"Unknown tool: {name}"}

        return {"result": MCP_TOOLS[name](args)}

    return {"error": "Unknown method"}


# =================================================
# 10. MCP Server Loop (stdio)
# =================================================

def mcp_server():
    """
    Exposes the LangGraph-based RAG system via MCP.
    """
    for line in sys.stdin:
        try:
            request = json.loads(line)
            response = handle_mcp_request(request)
            print(json.dumps(response), flush=True)
        except Exception as e:
            print(json.dumps({"error": str(e)}), flush=True)


# =================================================
# 11. Entrypoint
# =================================================

if __name__ == "__main__":
    # IMPORTANT:
    # This app runs ONLY as an MCP server.
    # No direct execution logic exists.
    mcp_server()