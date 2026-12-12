from intelliroute.llm.providers import SYSTEM_PROMPT, Completion, ProviderError


class FakeProvider:
    """Stands in for OpenAI / Gemini / Ollama in tests."""

    def __init__(self, available=True, fail_models=(), reason="offline"):
        self._available = available
        self.fail_models = set(fail_models)
        self.reason = reason
        self.calls = []

    def available(self, model_name):
        return (True, "") if self._available else (False, self.reason)

    def generate(self, model_name, prompt, max_tokens, system_prompt=SYSTEM_PROMPT):
        self.calls.append({"model": model_name, "max_tokens": max_tokens, "system_prompt": system_prompt})
        if model_name in self.fail_models:
            raise ProviderError(f"{model_name} is down")
        return Completion(f"answer from {model_name}", 40, 120, 850.0, "stop")

    def close(self):
        pass
