import os

HOST = os.getenv("DS_HOST", "127.0.0.1")
PORT = int(os.getenv("DS_PORT", "8080"))
DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL",
    "https://chat.deepseek.com",
)
