from app.services.llm_provider import LLMProviderService

llm = LLMProviderService()

result = llm.generate(
    system_prompt="You are a helpful assistant.",
    user_prompt="Reply with exactly: GEMINI_CONNECTION_SUCCESS",
    temperature=0,
    max_tokens=200,
)

print("\n--- GEMINI CONNECTION TEST ---")
print("Provider:", result.provider)
print("Model:", result.model)
print("Demo mode:", result.is_demo_mode)
print("Response:", result.text)
print("Error:", result.error)
print("Latency:", result.latency_ms, "ms")
