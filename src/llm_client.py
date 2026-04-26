"""
llm_client.py -- Phase 3: LLM Integration (vLLM on Lightning AI)

Interacts with the local vLLM API server running on port 8000.
"""

import requests
import json

class VLLMClient:
    """Client for vLLM OpenAI-compatible REST API."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
        base_url: str = "http://localhost:8000",
        max_tokens: int = 512,
        temperature: float = 0.1
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature

    def health_check(self) -> bool:
        """Verify vLLM server is running."""
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            # Some versions of vLLM use /v1/models for health check
            try:
                r = requests.get(f"{self.base_url}/v1/models", timeout=5)
                return r.status_code == 200
            except requests.RequestException:
                return False

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        """Make a chat completion request to vLLM."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except requests.exceptions.ConnectionError:
            print("ERROR: Could not connect to vLLM server. Is it running in Terminal 1?")
            return "ERROR: Connection failed."
        except Exception as e:
            print(f"LLM API Error: {e}")
            return f"ERROR: {str(e)}"

    def answer_with_kg_context(self, query: str, kg_context: str) -> str:
        """Answer a query using only the provided Knowledge Graph context."""
        system = (
            "You are a precise question-answering assistant.\n"
            "You are given structured knowledge extracted from a webpage as clear factual statements.\n"
            "Use ONLY this knowledge to answer.\n"
            "If the answer is not present in the knowledge, say exactly: 'Not found in knowledge.'\n"
            "Do not use any outside knowledge. Be concise and direct."
        )
        user = f"Knowledge:\n{kg_context}\n\nQuestion: {query}\nAnswer:"
        return self._call(system, user)

    def answer_with_raw_html(self, query: str, raw_html: str) -> str:
        """Baseline: Answer using raw HTML text."""
        from bs4 import BeautifulSoup
        
        # Extract basic text, truncate to avoid blowing up context window unnecessarily
        # Note: 32B model can handle 32k context, but for a fair baseline we just provide text.
        text = BeautifulSoup(raw_html, "html.parser").get_text(separator=" ", strip=True)
        text = " ".join(text.split())[:8000] # Provide up to 8000 chars

        system = (
            "You are a precise question-answering assistant.\n"
            "You are given raw text scraped from a webpage.\n"
            "Use ONLY this text to answer the question.\n"
            "If the answer is not present, say exactly: 'Not found.'\n"
            "Be concise and direct."
        )
        user = f"Webpage text:\n{text}\n\nQuestion: {query}\nAnswer:"
        return self._call(system, user)

    def switch_model(self, model: str):
        """Switch active model string (vLLM server must have it loaded)."""
        self.model = model


if __name__ == "__main__":
    print("=" * 70)
    print("  LLM CLIENT -- Phase 3 Test")
    print("=" * 70)
    
    client = VLLMClient()
    print(f"Checking vLLM server at {client.base_url}...")
    
    if client.health_check():
        print("[OK] vLLM server is running.")
        
        q = "Who won the Premier League?"
        ctx = "Manchester City won the Premier League. Arsenal was runner-up."
        print("\n[1] Testing KG Context Answer:")
        ans_kg = client.answer_with_kg_context(q, ctx)
        print(f"  Query: {q}")
        print(f"  Context: {ctx}")
        print(f"  Answer: {ans_kg}")
        
        html = "<html><body><p>Manchester City claimed the title ahead of Arsenal.</p></body></html>"
        print("\n[2] Testing Raw HTML Answer:")
        ans_raw = client.answer_with_raw_html(q, html)
        print(f"  Query: {q}")
        print(f"  HTML: {html}")
        print(f"  Answer: {ans_raw}")
        
    else:
        print("[SKIP] vLLM server is not running locally. Test skipped.")
        print("To run this test, start vLLM first using setup.sh instructions.")
