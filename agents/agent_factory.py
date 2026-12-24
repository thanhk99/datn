from .base_agent import BaseAgent
from .prompt_manager import PromptManager
from agents.agent_config import AGENT_CONFIGS

prompt_manager = PromptManager()

def create_agent(agent_type: str) -> BaseAgent:
    valid_agents = [
        "indicator_related",
        "price_related",
        "company_related",
        "market_related",
        "news_related",
        "trading_related",
        "vix_related",
        "general"
    ]
    
    if agent_type in valid_agents:
        prompt_key = f"{agent_type}_agent"
        # Provide a default fallback prompt string if the file doesn't exist yet
        default_prompt = f"You are an expert agent handling {agent_type} queries."
        prompt = prompt_manager.get_prompt(prompt_key, default_prompt)
        # Class name in CamelCase for display/debugging
        class_name = "".join(word.capitalize() for word in agent_type.split("_")) + "Agent"
        config = AGENT_CONFIGS.get(agent_type, {})
        return BaseAgent(class_name, prompt, config=config)
    
    # Fallback to 'general' if unknown agent_type is returned
    prompt = prompt_manager.get_prompt("general_agent", "You are a helpful general assistant.")
    config = AGENT_CONFIGS.get("general", {})
    return BaseAgent("GeneralAgent", prompt, config=config)
