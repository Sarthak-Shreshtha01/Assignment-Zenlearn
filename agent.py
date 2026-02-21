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
            # state_modifier="You are a ZenLearn AI assistant. Always use your tools to retrieve accurate information before answering."
        )

    def process_query(self, user_text: str) -> ZenLearnResponse:
        """Routes query through the LangGraph agent and enforces structured output."""
        
        # 1. The agent autonomously loops through Thought -> Action -> Observation
        result = self.agent_executor.invoke({"messages": [("user", user_text)]})
        agent_raw_response = result["messages"][-1].content
        
        # 2. Enforce the JSON structure on the final output
        structured_llm = self.llm.with_structured_output(ZenLearnResponse)
        structured_result = structured_llm.invoke(
            f"Extract the following response into the exact JSON schema required:\n\n{agent_raw_response}"
        )
        return structured_result