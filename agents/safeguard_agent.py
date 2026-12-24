from observability.monitor import observe_span
from .prompt_manager import PromptManager
from data_layer.llm_client import LLMClient
import json

class SafeGuardAgent:
    def __init__(self, prompt_manager: PromptManager = None, llm_client: LLMClient = None,
                 kev_client=None, use_kev: bool = False):
        self.use_kev = use_kev
        if use_kev and kev_client is not None:
            self.kev_client = kev_client
        else:
            # Legacy LLM path — giữ nguyên hoàn toàn
            self.prompt_manager = prompt_manager or PromptManager()
            self.system_prompt = self.prompt_manager.get_prompt("safeguard_agent", "Safeguard Default Prompt")
            self.llm_client = llm_client or LLMClient()

    @observe_span(name="safeguard_check", as_type="guardrail")
    def check(self, query: str, history: list = None) -> str:
        if self.use_kev:
            safeguard, _, _ = self.kev_client.predict_safeguard_and_route(query, history)
            return safeguard
        # ── Legacy LLM path (giữ nguyên) ──
        prompt = f"{self.system_prompt}\n\nUser Query: {query}"
        try:
            response = self.llm_client.generate(prompt=prompt)
            clean_json = response.replace("```json", "").replace("```", "").strip()
            data = json.loads(clean_json)
            return data.get("allow", "allow")
        except Exception as e:
            print(f"[SafeGuardAgent Error]: {e}")
            return "allow"
