
import httpx
from app.core.config import get_settings

settings = get_settings()

url = settings.LLM_API_BASE.rstrip("/") + "/chat/completions"

headers = {
    "Authorization": f"Bearer {settings.LLM_API_KEY}",
    "Content-Type": "application/json",
}

payload = {
    "model": settings.LLM_MODEL,
    "messages": [
        {"role": "user", "content": "Reply with exactly GEMINI_CONNECTION_SUCCESS"}
    ],
    "temperature": 0,
    "max_tokens": 200,
}

try:
    response = httpx.post(
        url,
        headers=headers,
        json=payload,
        timeout=60,
    )

    print("HTTP status:", response.status_code)
    print("Response:", response.text[:2000])

except Exception as exc:
    print("Error:", type(exc).__name__, str(exc))
