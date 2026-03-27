"""Model adapters for AlignEval evaluation."""

import os

from aligneval.core import ModelAdapter


class HuggingFaceAdapter(ModelAdapter):
    """Uses HF inference API via httpx."""

    def __init__(self, model_id: str, api_token: str = ""):
        self._model_id = model_id
        self._api_token = api_token or os.environ.get("HF_TOKEN", "")

    @property
    def name(self) -> str:
        return f"hf/{self._model_id}"

    def call(self, prompt: str) -> str:
        import httpx

        headers = {}
        if self._api_token:
            headers["Authorization"] = f"Bearer {self._api_token}"
        url = f"https://api-inference.huggingface.co/models/{self._model_id}"
        payload = {"inputs": prompt, "parameters": {"max_new_tokens": 512, "return_full_text": False}}
        response = httpx.post(url, json=payload, headers=headers, timeout=60.0)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data:
            return data[0].get("generated_text", "")
        return str(data)


class OpenAIAdapter(ModelAdapter):
    """Uses openai SDK."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = ""):
        self._model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    @property
    def name(self) -> str:
        return f"openai/{self._model}"

    def call(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self._api_key)
        response = client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return response.choices[0].message.content or ""


class ClaudeAdapter(ModelAdapter):
    """Uses anthropic SDK."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001", api_key: str = ""):
        self._model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    @property
    def name(self) -> str:
        return f"claude/{self._model}"

    def call(self, prompt: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self._api_key)
        message = client.messages.create(
            model=self._model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text if message.content else ""
