"""Shows why the first routing decision can take about 2 seconds on Windows.

`localhost` resolves to ::1 (IPv6) first, Ollama listens on 127.0.0.1 (IPv4), and the availability
check waits out its 2-second timeout before trying IPv4. Needs Ollama running.

Usage (from the project root):
    .venv\\Scripts\\python Review_II_Reference\\evidence\\ollama_address_check.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from intelliroute.llm.providers import OllamaProvider  # noqa: E402

for url in ("http://localhost:11434", "http://127.0.0.1:11434"):
    for _ in range(4):
        provider = OllamaProvider(url)
        start = time.perf_counter()
        ok, _reason = provider.available("llama3.2:3b")
        first = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        provider.available("llama3.2:3b")
        cached = (time.perf_counter() - start) * 1000
        provider.close()
        print(f"{url:<24} available={ok}  first check {first:7.1f} ms   cached check {cached:.3f} ms")
