import os
from observability.monitor import observe_span, flush_observations
from .router_agent import RouterAgent
from .safeguard_agent import SafeGuardAgent
from .agent_factory import create_agent
from data_layer.data_aggregator import DataAggregator
from data_layer.llm_client import LLMClient
from data_layer.kev_client import KevClient
from agents.agent_config import AGENT_CONFIGS

# Cờ bật/tắt Kev-9B (đọc từ .env — mặc định true)
_USE_KEV = os.getenv("USE_KEV", "true").lower().strip() == "true"

class AgentOrchestrator:
    def __init__(self):
        self.use_kev = _USE_KEV

        if self.use_kev:
            # ── Kev-9B path: 1 client dùng chung cho cả safeguard + routing ──
            self.kev_client = KevClient()
        else:
            # ── Legacy LLM path: giữ nguyên hoàn toàn ──
            safeguard_client = LLMClient(config=AGENT_CONFIGS.get("safeguard"))
            router_client = LLMClient(config=AGENT_CONFIGS.get("routing"))
            self.safeguard = SafeGuardAgent(llm_client=safeguard_client)
            self.router = RouterAgent(llm_client=router_client)

        self.data_aggregator = DataAggregator()

    @observe_span(name="orchestrate_request", as_type="chain")
    def handle_request(self, query: str, chat_history: list):
        try:
            if self.use_kev:
                # ── 1 HTTP call thay 2 LLM calls ──
                safeguard, agent_type, kev_ms = self.kev_client.predict_safeguard_and_route(
                    query, chat_history
                )
                print(f"🛡️ [Kev-9B System 1] safeguard={safeguard.upper()} | route={agent_type} | latency={kev_ms}ms", flush=True)
            else:
                # ── Legacy LLM path (giữ nguyên) ──
                safeguard = self.safeguard.check(query)
                agent_type = self.router.route(query)

            # 1. Safeguard Check
            if safeguard == "not_allow":
                return "Yêu cầu của bạn bị từ chối do vi phạm chính sách an toàn nội dung."

            # 2. Init Agent
            agent = create_agent(agent_type)

            # 3. Init specific LLMClient for this agent
            config_key = agent_type if agent_type in AGENT_CONFIGS else "general"
            if config_key == "other": config_key = "general"
            agent_client = LLMClient(config=AGENT_CONFIGS.get(config_key))

            # 4. Run Agent
            response = agent.run(query, chat_history, self.data_aggregator, agent_client)
            return response
        finally:
            flush_observations()


