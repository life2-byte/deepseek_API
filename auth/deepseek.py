import os
from dotenv import load_dotenv

load_dotenv()


class DeepSeekSessionStore:
    def __init__(self, env_var="DEEPSEEK_TOKEN"):
        self.env_var = env_var

    def exists(self):
        return bool(os.getenv(self.env_var))

    def load(self):
        token = os.getenv(self.env_var)

        if not token:
            raise ValueError(
                f"{self.env_var} environment variable is not set or empty"
            )

        return {
            "userToken": token
        }