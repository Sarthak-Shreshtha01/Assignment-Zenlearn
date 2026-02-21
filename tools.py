from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import config

# Initialize Free Web Search Tool
web_search_tool = DuckDuckGoSearchRun()

# Initialize Vector Store Retriever
embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
vector_store = Chroma(persist_directory=config.VECTOR_DB_PATH, embedding_function=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

@tool
def search_zenlearn_rag(query: str) -> str:
    """Search the internal ZenLearn RAG knowledge base for educational content."""
    docs = retriever.invoke(query)
    if not docs:
        return "No internal documents found."
    
    print(f"RAG Search found {len(docs)} relevant documents. Returning content snippets...");
    print("---- RAG Search Results ----")
    print("\n\n".join([f"Source: {d.metadata.get('source', 'Unknown')}\nContent: {d.page_content[:200]}..." for d in docs]))
    return "\n\n".join([f"Source: {d.metadata.get('source', 'Unknown')}\nContent: {d.page_content}" for d in docs])

@tool
def google_web_search(query: str) -> str:
    """Search the web for real-time, up-to-date information."""
    print(f"Performing web search for query: '{query}'")
    print("---- Web Search Results ----")
    print(web_search_tool.invoke(query))
    return web_search_tool.invoke(query)

# The list of tools we will pass to the agent
agent_tools = [search_zenlearn_rag, google_web_search]