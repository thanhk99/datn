import json
from observability.monitor import observe_span
from .prompt_manager import PromptManager
from data_layer.llm_client import LLMClient

class RouterAgent:
    def __init__(self, llm_client: LLMClient = None, prompt_manager: PromptManager = None,
                 kev_client=None, use_kev: bool = False):
        self.use_kev = use_kev
        if use_kev and kev_client is not None:
            self.kev_client = kev_client
        else:
            # Legacy LLM path — giữ nguyên hoàn toàn
            self.llm_client = llm_client or LLMClient()
            self.prompt_manager = prompt_manager or PromptManager()
            self.system_prompt = self.prompt_manager.get_prompt("router_agent", "Router Default Prompt")

    @observe_span(name="router_classify", as_type="agent")
    def route(self, query: str, history: list = None) -> str:
        if self.use_kev:
            _, agent_class, _ = self.kev_client.predict_safeguard_and_route(query, history)
            return agent_class
        # ── Legacy LLM path (giữ nguyên) ──
        try:
            response_text = self.llm_client.generate(self.system_prompt, query)
            # Try parsing JSON, stripping Markdown JSON blocks if any
            clean_json = response_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(clean_json)
            agent_class = data.get("class", "general")
            if agent_class in ["other"]:
                return "general"
            if agent_class == "vix_related":
                return "vix_related"
            return agent_class
        except Exception as e:
            return "general"
