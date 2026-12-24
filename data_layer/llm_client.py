import os
import json
from dotenv import load_dotenv
from observability.monitor import observe_generation
from openai import OpenAI

load_dotenv()


class LLMClientFactory:
    @staticmethod
    def create(config: dict = None, base_url: str = None):
        """Luôn sử dụng Cloud OpenAI-compatible Client (ckey.vn) — đã bỏ hoàn toàn Ollama local."""
        return CloudLLMClient(config, base_url=base_url)


class CloudLLMClient:
    def __init__(self, config: dict = None, base_url: str = None):
        self.config = config or {}
        self.model = self.config.get("model") or os.getenv("CLOUD_MODEL_NAME", "gpt-6-luna")
        self.api_key = os.getenv("CLOUD_API_KEY", "")
        self.base_url = base_url or os.getenv("CLOUD_MODEL_URL", "https://ckey.vn/v1")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate(self, prompt: str, context: dict = None, chat_history: list = None, timeout: int = 60) -> str:
        res = self.generate_with_tools([{"role": "user", "content": prompt}], [], context, chat_history)
        return res.get("content", "")

    @observe_generation(name="cloud_llm_generation")
    def generate_with_tools(self, messages: list, tool_schemas: list = None, context: dict = None, chat_history: list = None) -> dict:
        api_messages = []
        if context:
            api_messages.append({"role": "system", "content": f"Bối cảnh dữ liệu: {json.dumps(context, ensure_ascii=False)}"})
            
        if chat_history:
            for msg in chat_history:
                # Hỗ trợ format chat_history cũ từ agent_bot.py
                if "user" in msg and "agent" in msg:
                    api_messages.append({"role": "user", "content": msg["user"]})
                    api_messages.append({"role": "assistant", "content": msg["agent"]})
                else:
                    api_messages.append(msg)
            
        for msg in messages:
            formatted_msg = dict(msg)
            if formatted_msg.get("role") == "assistant" and formatted_msg.get("tool_calls"):
                # OpenAI/DeepSeek spec: assistant message with tool_calls must have content=None
                formatted_msg["content"] = None
                formatted_tc = []
                for tc in formatted_msg["tool_calls"]:
                    # Nếu đã có format chuẩn (từ lần reformat trước), giữ nguyên
                    if "function" in tc and "type" in tc:
                        formatted_tc.append(tc)
                    else:
                        # Convert từ format nội bộ sang format DeepSeek API
                        args = tc.get("arguments", {})
                        if isinstance(args, dict):
                            args = json.dumps(args, ensure_ascii=False)
                        formatted_tc.append({
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": args
                            }
                        })
                formatted_msg["tool_calls"] = formatted_tc
            elif formatted_msg.get("role") == "tool":
                # DeepSeek tool result: chỉ cần role, tool_call_id, content
                # Bỏ trường "name" vì DeepSeek không chấp nhận
                formatted_msg = {
                    "role": "tool",
                    "tool_call_id": formatted_msg.get("tool_call_id", ""),
                    "content": str(formatted_msg.get("content", ""))
                }
            api_messages.append(formatted_msg)
        
        tools = []
        if tool_schemas:
            for ts in tool_schemas:
                fn = dict(ts)
                # Đảm bảo parameters luôn có type: "object" 
                if "parameters" not in fn or not fn["parameters"]:
                    fn["parameters"] = {"type": "object", "properties": {}}
                elif "type" not in fn["parameters"]:
                    fn["parameters"]["type"] = "object"
                tools.append({
                    "type": "function",
                    "function": fn
                })
        
        kwargs = {
            "model": self.model,
            "messages": api_messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            
        if "temperature" in self.config:
            kwargs["temperature"] = self.config["temperature"]
            
        try:
            response = self.client.chat.completions.create(**kwargs)
            msg = response.choices[0].message
            
            result = {"content": msg.content or "", "tool_calls": []}
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    result["tool_calls"].append({
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": json.loads(tc.function.arguments)
                    })
            if hasattr(response, "usage") and response.usage:
                result["_usage"] = {
                    "input": getattr(response.usage, "prompt_tokens", 0),
                    "output": getattr(response.usage, "completion_tokens", 0),
                    "total": getattr(response.usage, "total_tokens", 0)
                }
            return result
        except Exception as e:
            return {"content": f"Error: Cloud LLM API error ({e})", "tool_calls": []}


# Alias tương thích ngược
DeepSeekClient = CloudLLMClient


class LLMClient:
    """
    Alias class for backward compatibility with existing agent code.
    Using __new__ to return the correct client instance from the Factory.
    """
    def __new__(cls, config: dict = None, base_url: str = None):
        return LLMClientFactory.create(config, base_url)
