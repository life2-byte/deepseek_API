import asyncio
import json
from typing import Any

import httpx

from auth.deepseek import DeepSeekSessionStore
from config import DEEPSEEK_BASE_URL
from pow.solver import DeepSeekPoWSolver


class DeepSeekAdapter:
    def __init__(self):
        self.session = DeepSeekSessionStore()
        self.pow = DeepSeekPoWSolver()
        self._convs: dict[str, dict[str, Any]] = {}   # conversation id -> {"session_id", "parent_id"}
        self._locks: dict[str, asyncio.Lock] = {}

        self.client = httpx.AsyncClient(
            base_url=DEEPSEEK_BASE_URL,
            timeout=120,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 "
                    "(KHTML, like Gecko) "
                    "Chrome/140.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json, text/plain, */*",
            },
        )

    def ready(self) -> bool:
        try:
            self.session.load()
            return True
        except Exception:
            return False

    async def _create_chat_session(self) -> str:
        auth = self.session.load()

        response = await self.client.post(
            "/api/v0/chat_session/create",
            headers={
                "Authorization": f"Bearer {auth['userToken']}",
                "Content-Type": "application/json",
            },
            json={},
        )

        response.raise_for_status()

        data = response.json()

        session_id = (
            data.get("data", {})
            .get("biz_data", {})
            .get("chat_session", {})
            .get("id")
            or data.get("data", {}).get("session_id")
            or data.get("session_id")
        )

        if not session_id:
            raise RuntimeError(
                f"Could not find chat session ID: {data}"
            )

        return session_id

    async def _get_pow_challenge(self) -> dict:
        auth = self.session.load()

        response = await self.client.post(
            "/api/v0/chat/create_pow_challenge",
            headers={
                "Authorization": f"Bearer {auth['userToken']}",
                "Content-Type": "application/json",
            },
            json={
                "target_path": "/api/v0/chat/completion",
            },
        )

        response.raise_for_status()

        data = response.json()

        if data.get("code") != 0:
            raise RuntimeError(
                f"PoW challenge failed: {data}"
            )

        return data

    async def _solve_pow(self) -> str:
        data = await self._get_pow_challenge()

        challenge = (
            data.get("data", {})
            .get("biz_data", {})
            .get("challenge")
        )

        if not challenge:
            raise RuntimeError(
                f"PoW challenge missing: {data}"
            )

        print("PoW challenge received.")
        print("Solving PoW...")

        result = self.pow.solve(challenge)

        print("PoW solved.")

        return result
    def _parse_sse(self, text: str) -> str:
        import json

        parts = []

        for line in text.splitlines():
            if not line.startswith("data: "):
                continue

            raw = line[6:]

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if not isinstance(data, dict):
                continue

            value = data.get("v")

            # Ignore protocol/status values
            if isinstance(value, str):
                if value in {"FINISHED", "WIP"}:
                    continue

                # Ignore other protocol paths/status updates
                if data.get("p") in {
                    "response/status",
                    "response",
                    "response/fragments/-1/content",
                }:
                    if data.get("o") in {"SET", "BATCH"}:
                        continue

                parts.append(value)
                continue

            # Initial response object
            if isinstance(value, dict):
                response = value.get("response", {})
                fragments = response.get("fragments", [])

                for fragment in fragments:
                    content = fragment.get("content")

                    if content:
                        parts.append(content)

        return "".join(parts)
    
    async def _completion(
        self,
        session_id: str,
        user_message: str,
        pow_response: str,
        parent_id: Any = None,
    ) -> tuple[str, Any]:

        auth = self.session.load()

        headers = {
            "Authorization": f"Bearer {auth['userToken']}",
            "Content-Type": "application/json",
            "X-DS-PoW-Response": pow_response,
        }

        payload = {
            "chat_session_id": session_id,
            "parent_message_id": parent_id,
            "model_type": "default",
            "prompt": user_message,
            "ref_file_ids": [],
            "thinking_enabled": False,
            "search_enabled": False,
            "action": None,
            "preempt": False,
        }

        response = await self.client.post(
            "/api/v0/chat/completion",
            headers=headers,
            json=payload,
        )

        print("COMPLETION STATUS:", response.status_code)

        if response.status_code >= 400:
            print("COMPLETION BODY:", response.text)

        response.raise_for_status()

        return self._parse_sse(response.text), self._message_id(response.text)

    @staticmethod
    def _message_id(text: str) -> Any:
        """The id of DeepSeek's reply (needed as parent_message_id for the next message of the same chat)."""
        found = None
        for line in text.splitlines():
            if not line.startswith("data: "):
                continue
            try:
                data = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            if data.get("response_message_id") is not None:
                found = data["response_message_id"]
            value = data.get("v")
            if isinstance(value, dict) and isinstance(value.get("response"), dict):
                if value["response"].get("message_id") is not None:
                    found = value["response"]["message_id"]
        return found

    @staticmethod
    def _text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):  # [{"type": "text", "text": "..."}]
            return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return "" if content is None else str(content)

    def _transcript(self, messages: list[dict[str, Any]]) -> str:
        """A whole conversation as one prompt, for a chat that has no history yet."""
        if len(messages) == 1:
            return self._text(messages[0].get("content"))
        parts = [f"[{m['role']}]\n{self._text(m.get('content'))}" for m in messages]
        return "\n\n".join(parts) + "\n\n[assistant]\n(continue as the assistant: answer the last message)"

    def _new_message(self, messages: list[dict[str, Any]]) -> str:
        """Only what is new since DeepSeek's last reply: the user messages after the last assistant message."""
        tail: list[str] = []
        for m in reversed(messages):
            if m["role"] == "assistant":
                break
            if m["role"] == "user":
                tail.append(self._text(m.get("content")))
        return "\n\n".join(reversed(tail))

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = False,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:

        if stream:
            raise NotImplementedError(
                "Streaming will be added after normal completion works."
            )

        if not messages:
            raise ValueError("messages cannot be empty")

        if not conversation_id:  # stateless request: own chat, whole conversation in one prompt
            return await self._once(model, messages, None)

        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:  # two requests of one conversation must not fork it
            return await self._once(model, messages, conversation_id)

    async def _once(self, model: str, messages: list[dict[str, Any]], conv: str | None) -> dict[str, Any]:
        state = self._convs.get(conv) if conv else None
        for attempt in (0, 1):
            fresh = state is None
            if fresh:
                state = {"session_id": await self._create_chat_session(), "parent_id": None}
                prompt = self._transcript(messages)
                print("Session created:", state["session_id"], f"(conversation {conv})" if conv else "")
            else:
                prompt = self._new_message(messages)
                print("Session reused:", state["session_id"], "parent", state["parent_id"])
            if not prompt.strip():
                raise ValueError("No user message found")
            try:
                pow_response = await self._solve_pow()
                text, message_id = await self._completion(state["session_id"], prompt, pow_response, state["parent_id"])
            except Exception:
                if fresh or attempt == 1:
                    raise
                # the saved chat is gone or broken (deleted, expired): start a new one with the whole conversation
                self._convs.pop(conv, None)
                state = None
                continue
            if conv:
                state["parent_id"] = message_id if message_id is not None else state["parent_id"]
                self._convs[conv] = state
            return {
                "id": state["session_id"],
                "object": "chat.completion",
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            }
        raise RuntimeError("unreachable")
