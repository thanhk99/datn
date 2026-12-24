import os

class PromptManager:
    """Manages loading and caching system prompts from txt files."""
    def __init__(self, prompts_dir: str = None):
        if prompts_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            prompts_dir = os.path.join(base_dir, "prompts")
        self.prompts_dir = prompts_dir
        self._cache = {}

    def get_prompt(self, prompt_name: str, default: str = "") -> str:
        """Retrieves prompt content by name (without extension)."""
        content = default
        if prompt_name in self._cache:
            content = self._cache[prompt_name]
        else:
            file_path = os.path.join(self.prompts_dir, f"{prompt_name}.txt")
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    self._cache[prompt_name] = content

        if content:
            from datetime import datetime
            current_time_str = datetime.now().strftime("%A, %d/%m/%Y %H:%M:%S")
            content = content.replace("{{CURRENT_DATETIME}}", current_time_str)
            content = content.replace("{{#1747993661653.text#}}", current_time_str)
            
        return content
