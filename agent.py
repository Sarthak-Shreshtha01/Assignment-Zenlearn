from pydantic import BaseModel, Field
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from tools import agent_tools
import config

class ZenLearnResponse(BaseModel):
    """Strict JSON output schema."""
    final_answer: str = Field(description="The comprehensive, user-friendly answer to the query.")
    sources_used: List[str] = Field(description="List of exact document names or web URLs referenced.")

class ZenLearnAgent:
    def __init__(self):
        # The integration checks for GOOGLE_API_KEY first
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0, 
            google_api_key=config.GOOGLE_API_KEY
        )
        
        self.agent_executor = create_react_agent(
            self.llm, 
            agent_tools
        )

    def process_query(self, user_text: str) -> ZenLearnResponse:
        """Routes query through the LangGraph agent and enforces structured output."""
        
        # 1. The agent autonomously loops through Thought -> Action -> Observation
        system_instruction = "You are a ZenLearn AI assistant. Always use your tools to retrieve accurate information before answering. When providing your final answer, explicitly list all sources you used (document names or URLs)."
        result = self.agent_executor.invoke({"messages": [("system", system_instruction), ("user", user_text)]})
        
        # Collect all messages to extract sources
        all_messages = result["messages"]
        agent_raw_response = all_messages[-1].content
        
        # Extract sources from tool calls in the conversation
        sources = []
        for msg in all_messages:
            # Check if message has tool calls or is a tool message
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                # Look for source references in RAG tool responses
                if "Source:" in msg.content:
                    # Extract source names from the content
                    lines = msg.content.split('\n')
                    for line in lines:
                        if line.strip().startswith('Source:'):
                            source = line.replace('Source:', '').strip()
                            if source != 'Unknown' and source not in sources:
                                sources.append(source)
        
        # 2. Enforce the JSON structure on the final output
        structured_llm = self.llm.with_structured_output(ZenLearnResponse)
        
        # Include extracted sources in the prompt
        extraction_prompt = f"""Extract the following response into the exact JSON schema required.
        
Agent Response:
{agent_raw_response}

Sources Found: {', '.join(sources) if sources else 'web search or general knowledge'}

Provide a comprehensive final_answer and list all sources_used (document names or 'web search')."""
        
        structured_result = structured_llm.invoke(extraction_prompt)
        
        # If structured output didn't capture sources, add them manually
        if not structured_result.sources_used and sources:
            structured_result.sources_used = sources
        
        return structured_result