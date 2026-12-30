"""Web chat for the weather assistant. Run with: uv run app.py"""

import asyncio
import sys
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from openai import APIConnectionError, APIStatusError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from host import ChatHost

HOST = "127.0.0.1"  # Only this computer can open the chat.
PORT = 8000
CHAT_PAGE = Path(__file__).parent / "chat.html"
MAX_HISTORY = 20


@asynccontextmanager
async def lifespan(app: Starlette):
    """Connect to the MCP servers on startup and disconnect on shutdown."""
    chat_host = ChatHost()
    try:
        await chat_host.connect_mcp_clients()
        app.state.chat_host = chat_host
        # All questions share one browser page, so answer one at a time.
        app.state.lock = asyncio.Lock()
        if "--no-browser" not in sys.argv:
            asyncio.get_running_loop().call_later(
                1, webbrowser.open, f"http://{HOST}:{PORT}"
            )
        yield
    finally:
        await chat_host.cleanup()


async def home(request: Request):
    return FileResponse(CHAT_PAGE)


def error_message(error: Exception) -> str:
    if isinstance(error, APIStatusError):
        if error.status_code == 429:
            return "הגעת למגבלת השימוש החינמי של Gemini. כדאי להמתין דקה ולנסות שוב."
        if error.status_code >= 500:
            return "השרתים של Gemini עמוסים כרגע. כדאי לנסות שוב בעוד כמה דקות."
        if error.status_code in (400, 401, 403):
            return "Gemini דחה את הבקשה. כדאי לבדוק את המפתח בקובץ .env."
    if isinstance(error, APIConnectionError):
        return "אין תגובה מ-Gemini. כדאי לבדוק את החיבור לאינטרנט ולנסות שוב."
    return "אירעה שגיאה. הפרטים מופיעים בחלון שבו הצ'אט רץ."


async def chat(request: Request):
    if not request.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse({"error": "נדרשת בקשת JSON."}, status_code=415)
    try:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in (await request.json())["messages"][-MAX_HISTORY:]
            if m["role"] in ("user", "assistant") and isinstance(m["content"], str)
        ]
    except (ValueError, KeyError, TypeError):
        history = []
    if not history or history[-1]["role"] != "user" or not history[-1]["content"].strip():
        return JSONResponse({"error": "לא התקבלה שאלה."}, status_code=400)

    try:
        async with request.app.state.lock:
            answer, tools = await request.app.state.chat_host.ask(history)
    except Exception as e:
        print(f"Chat error: {type(e).__name__}: {e}")
        return JSONResponse({"error": error_message(e)}, status_code=502)

    return JSONResponse({"answer": answer or "לא התקבלה תשובה. כדאי לנסח מחדש.", "tools": tools})


app = Starlette(
    routes=[Route("/", home), Route("/chat", chat, methods=["POST"])],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])],
    lifespan=lifespan,
)

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
