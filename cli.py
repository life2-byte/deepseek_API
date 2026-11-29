import sys
import httpx

BASE = "http://127.0.0.1:8000"

prompt = " ".join(sys.argv[1:]).strip()

if not prompt:
    print('Usage: python cli.py "your message"')
    raise SystemExit(1)

payload = {
    "model": "deepseek-web",
    "messages": [{"role": "user", "content": prompt}],
    "stream": False,
}

r = httpx.post(
    f"{BASE}/v1/chat/completions",
    json=payload,
    timeout=60,
)

if r.status_code >= 400:
    print(r.text)
    raise SystemExit(1)

data = r.json()
print(data["choices"][0]["message"]["content"])
