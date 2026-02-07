import os
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination

# Load the variables from .env
load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")

async def run_analysis_workflow(doc_text, model, max_tokens):
    # Check if API key exists
    if not API_KEY:
        raise ValueError("API Key not found! Please check your .env file.")

    # 1. Initialize Client
    model_client = OpenAIChatCompletionClient(
        model=model,
        api_key=API_KEY, 
        base_url="https://openrouter.ai/api/v1",
        model_info={
            "vision": False, 
            "function_calling": True, 
            "json_output": True, 
            "family": "unknown"
        },
        max_tokens=max_tokens
    )

    # 2. Define the Team
    agent_summary = AssistantAgent(
        "Summary_Agent", model_client=model_client,
        system_message="Summarize the document while preserving intent and constraints."
    )

    agent_action = AssistantAgent(
        "Action_Agent", model_client=model_client,
        system_message="Extract actionable tasks with Metadata: Task, Owner, Deadline, Dependencies."
    )

    agent_risk = AssistantAgent(
        "Risk_Agent", model_client=model_client,
        system_message="Identify unresolved questions, assumptions, and risks."
    )

    agent_consolidator = AssistantAgent(
        "Consolidator", model_client=model_client,
        system_message="""Combine all findings into ONE JSON object. 
        Structure: {"summary": "", "action_items": [], "risks_and_issues": {}}
        Respond ONLY with JSON. End with TERMINATE."""
    )

    # 3. Setup Coordination
    termination = TextMentionTermination("TERMINATE")
    team = RoundRobinGroupChat(
        [agent_summary, agent_action, agent_risk, agent_consolidator], 
        termination_condition=termination
    )

    # 4. Execute
    history = []
    async for message in team.run_stream(task=f"Process this document: {doc_text}"):
        if hasattr(message, 'content'):
            history.append({"agent": message.source, "content": message.content})
    
    return history