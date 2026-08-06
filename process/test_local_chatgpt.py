"""Manual smoke test for an explicitly configured OpenAI-compatible server."""

import os

import openai


api_key = os.environ.get("ATTACKWEAVER_LLM_API_KEY")
model = os.environ.get("ATTACKWEAVER_LLM_MODEL")
if not api_key or not model:
    raise RuntimeError(
        "ATTACKWEAVER_LLM_API_KEY and ATTACKWEAVER_LLM_MODEL are required"
    )

client = openai.OpenAI(
    base_url=os.environ.get(
        "ATTACKWEAVER_LLM_BASE_URL", "http://localhost:8000/v1"
    ),
    api_key=api_key,
)

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "你好，介绍一下你自己"}],
)

print(response.choices[0].message.content)
