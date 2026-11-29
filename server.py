from typing import Any, List, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict

from adapters.deepseek import DeepSeekAdapter
from config import HOST, PORT

app = FastAPI(title="Local DeepSeek Gateway", version="0.2.0")
adapter = DeepSeekAdapter()


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = ""


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")   # tools, temperature... are accepted (and ignored) instead of dropped silently
    model: str = "deepseek-web"
    messages: List[Message]
    stream: bool = False
    conversation_id: Optional[str] = None
    user: Optional[str] = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "adapter": "deepseek",
        "ready": adapter.ready(),
    }


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest, x_conversation_id: Optional[str] = Header(default=None)):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    conversation = req.conversation_id or x_conversation_id or req.user

    try:
        return await adapter.chat(
            model=req.model,
            messages=[m.model_dump() for m in req.messages],
            stream=req.stream,
            conversation_id=conversation,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
