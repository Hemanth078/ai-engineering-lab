
import httpx
from app.core.config import get_settings

settings = get_settings()

url = settings.LLM_API_BASE.rstrip("/") + "/models"
headers = {"Authorization": f"Bearer {settings.LLM_API_KEY}"}

try:
    response = httpx.get(url, headers=headers, timeout=20)
    print("HTTP status:", response.status_code)
    print("Response:", response.text[:1500])
except Exception as exc:
    print("Connection error:", type(exc).__name__, str(exc))
