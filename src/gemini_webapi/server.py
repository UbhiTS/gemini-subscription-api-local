"""
OpenAI-compatible API server for gemini-webapi.

Exposes your Gemini subscription as a local HTTP endpoint that speaks the
OpenAI Chat Completions API format, so any tool that supports
"OpenAI-compatible" backends (Cursor, Continue, LM Studio clients, etc.)
can use it as-is.

Usage
-----
    # Set cookies as environment variables (or pass via CLI args)
    set SECURE_1PSID=your_cookie_value
    set SECURE_1PSIDTS=your_cookie_value          # optional

    # Start the server
    python -m gemini_webapi.server

    # Or with explicit args
    python -m gemini_webapi.server --1psid "..." --1psidts "..." --port 8080

    # Then point any OpenAI-compatible client at:
    #   Base URL:  http://localhost:8000/v1
    #   API Key:   anything (not validated)
    #
    # Example with curl:
    #   curl http://localhost:8000/v1/chat/completions \\
    #     -H "Content-Type: application/json" \\
    #     -d '{"model":"gemini-3.0-flash","messages":[{"role":"user","content":"Hello!"}]}'
"""

import argparse
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .client import GeminiClient, ChatSession
from .constants import Model
from .utils import logger


# ---------------------------------------------------------------------------
# Pydantic models (OpenAI-compatible request/response schemas)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    model_config = {"extra": "allow"}
    role: str
    content: str | list | None = ""

    @field_validator("content", mode="before")
    @classmethod
    def flatten_content(cls, v):
        """Handle OpenAI multi-modal content format (list of objects)."""
        if isinstance(v, list):
            parts = []
            for item in v:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(item.get("text", ""))
                    # skip image_url and other types for now
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        if v is None:
            return ""
        return v


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "allow"}
    model: str = "unspecified"
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    # Gemini-specific extras (optional)
    gem: str | None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)


class DeltaMessage(BaseModel):
    role: str | None = None
    content: str | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]


class ModelObject(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "google"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelObject]


# ---------------------------------------------------------------------------
# Global client reference (initialised at startup)
# ---------------------------------------------------------------------------

_gemini_client: GeminiClient | None = None
_chat_sessions: dict[str, ChatSession] = {}


def _resolve_model(model_name: str) -> Model | str:
    """Map an incoming model name to a gemini_webapi Model enum value."""
    # Allow OpenAI-style names as aliases
    _aliases: dict[str, str] = {
        "gpt-4": "gemini-3.0-pro",
        "gpt-4o": "gemini-3.0-flash",
        "gpt-3.5-turbo": "gemini-3.0-flash",
    }
    name = _aliases.get(model_name, model_name)
    try:
        return Model.from_name(name)
    except ValueError:
        # Fall back to "unspecified" for unknown names
        if name == "unspecified":
            return Model.UNSPECIFIED
        return name


def _build_prompt(messages: list[ChatMessage]) -> tuple[str, str | None]:
    """
    Collapse an OpenAI-style message list into a single prompt string.

    Returns (prompt, system_instruction | None).

    The Gemini web app doesn't natively support multi-turn via the API the
    same way OpenAI does, so we concatenate messages with role labels. The
    system message (if any) is extracted separately so it can be passed as a
    Gem instruction when supported.
    """
    system_parts: list[str] = []
    conversation_parts: list[str] = []

    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        elif msg.role == "user":
            conversation_parts.append(msg.content)
        elif msg.role == "assistant":
            conversation_parts.append(f"[Previous assistant response]\n{msg.content}")
        else:
            conversation_parts.append(f"[{msg.role}]\n{msg.content}")

    system_instruction = "\n\n".join(system_parts) if system_parts else None

    # If there's a system instruction AND conversation, prepend it as context
    if system_instruction and conversation_parts:
        prompt = (
            f"[System Instruction]\n{system_instruction}\n\n"
            + "\n\n".join(conversation_parts)
        )
    elif system_instruction:
        prompt = system_instruction
    else:
        prompt = "\n\n".join(conversation_parts)

    return prompt, system_instruction


def _make_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token)."""
    return max(1, len(text) // 4)


def _format_images(images: list, seen_urls: set | None = None) -> str:
    """
    Format image objects as both markdown image links and plain-text URLs.

    OpenClaw (and some other clients) only render base64 data-URL images in
    markdown; external URLs in ``![alt](url)`` syntax are stripped.  To ensure
    the caller always sees *something*, we emit:
      1. Markdown image syntax (works in clients that render it), and
      2. A plain-text clickable link line (universal fallback).

    When *seen_urls* is provided, images whose URL has already been emitted are
    skipped (important for streaming, where each partial ``ModelOutput``
    carries the cumulative image list).

    Returns an empty string when there are no new images to report.
    """
    parts: list[str] = []
    for img in images:
        if seen_urls is not None:
            if img.url in seen_urls:
                continue
            seen_urls.add(img.url)
        alt = img.alt or img.title or "image"
        parts.append(f"![{alt}]({img.url})\n[🖼️ View Image]({img.url})")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise + tear down the Gemini client."""
    global _gemini_client

    secure_1psid = os.environ.get("SECURE_1PSID", "")
    secure_1psidts = os.environ.get("SECURE_1PSIDTS", "")
    proxy = os.environ.get("GEMINI_PROXY", None)

    _gemini_client = GeminiClient(
        secure_1psid=secure_1psid or None,
        secure_1psidts=secure_1psidts or None,
        proxy=proxy,
    )
    await _gemini_client.init(
        timeout=300,
        auto_close=False,
        auto_refresh=True,
        verbose=True,
    )
    logger.info("API server ready — Gemini client initialised.")

    yield  # app is running

    await _gemini_client.close()
    logger.info("Gemini client closed.")


app = FastAPI(
    title="Gemini Local API",
    description="OpenAI-compatible local API server backed by your Gemini subscription.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/v1/models")
async def list_models() -> ModelListResponse:
    """List available models."""
    models = []
    for m in Model:
        if m == Model.UNSPECIFIED:
            continue
        models.append(ModelObject(id=m.model_name))
    return ModelListResponse(data=models)


@app.get("/v1/models/{model_id:path}")
async def get_model(model_id: str) -> ModelObject:
    """Retrieve a single model."""
    try:
        m = Model.from_name(model_id)
        return ModelObject(id=m.model_name)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint."""
    if _gemini_client is None:
        raise HTTPException(status_code=503, detail="Gemini client not initialised.")

    if not request.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty.")

    model = _resolve_model(request.model)
    prompt, _ = _build_prompt(request.messages)

    client = _gemini_client  # local ref for type narrowing

    if request.stream:
        return StreamingResponse(
            _stream_response(prompt, model, request, client),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Non-streaming ---
    try:
        output = await client.generate_content(
            prompt=prompt,
            model=model,
            gem=request.gem,
        )
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=502, detail=str(e))

    # Debug: log what the client returned
    logger.info(
        f"[non-stream] candidates={len(output.candidates)}, "
        f"text_len={len(output.text or '')}, "
        f"images={len(output.images)}, "
        f"web_images={len(output.candidates[output.chosen].web_images)}, "
        f"generated_images={len(output.candidates[output.chosen].generated_images)}"
    )
    if output.text:
        logger.debug(f"[non-stream] text preview: {(output.text or '')[:200]!r}")
    for i, img in enumerate(output.images):
        logger.info(f"[non-stream] image[{i}]: type={type(img).__name__}, url={img.url[:80]}..., alt={img.alt!r}")

    response_text = output.text or ""
    image_md = _format_images(output.images)
    if image_md:
        response_text = f"{response_text}\n\n{image_md}".strip()
    logger.info(f"[non-stream] final response_text length: {len(response_text)}")
    if not response_text:
        logger.warning("[non-stream] Response is EMPTY — no text and no images were returned.")
    completion_id = _make_id()

    return ChatCompletionResponse(
        id=completion_id,
        created=int(time.time()),
        model=request.model,
        choices=[
            Choice(
                message=ChatMessage(role="assistant", content=response_text),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=_estimate_tokens(prompt),
            completion_tokens=_estimate_tokens(response_text),
            total_tokens=_estimate_tokens(prompt) + _estimate_tokens(response_text),
        ),
    )


async def _stream_response(
    prompt: str,
    model: Model | str,
    request: ChatCompletionRequest,
    client: GeminiClient,
) -> AsyncGenerator[str, None]:
    """Yield SSE chunks in OpenAI streaming format."""
    completion_id = _make_id()
    created = int(time.time())

    # First chunk: role
    first_chunk = ChatCompletionStreamResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[StreamChoice(delta=DeltaMessage(role="assistant", content=""))],
    )
    yield f"data: {first_chunk.model_dump_json()}\n\n"

    chunk_count = 0
    total_text_len = 0
    total_images = 0
    seen_image_urls: set[str] = set()

    try:
        async for partial in client.generate_content_stream(
            prompt=prompt,
            model=model,
            gem=request.gem,
        ):
            chunk_count += 1
            delta_text = partial.text_delta

            if delta_text:
                total_text_len += len(delta_text)
                chunk = ChatCompletionStreamResponse(
                    id=completion_id,
                    created=created,
                    model=request.model,
                    choices=[
                        StreamChoice(delta=DeltaMessage(content=delta_text))
                    ],
                )
                yield f"data: {chunk.model_dump_json()}\n\n"

            # Stream image references as markdown when they arrive
            image_md = _format_images(partial.images, seen_urls=seen_image_urls)
            if image_md:
                total_images += 1
                img_chunk = ChatCompletionStreamResponse(
                    id=completion_id,
                    created=created,
                    model=request.model,
                    choices=[
                        StreamChoice(delta=DeltaMessage(content="\n\n" + image_md))
                    ],
                )
                yield f"data: {img_chunk.model_dump_json()}\n\n"

    except Exception as e:
        logger.error(f"Stream error: {e}")
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "server_error",
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"


    # Final chunk
    done_chunk = ChatCompletionStreamResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[StreamChoice(delta=DeltaMessage(), finish_reason="stop")],
    )
    yield f"data: {done_chunk.model_dump_json()}\n\n"
    yield "data: [DONE]\n\n"


# Health check
@app.get("/health")
async def health():
    return {"status": "ok", "gemini_client_running": _gemini_client is not None and _gemini_client._running}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Start an OpenAI-compatible API server for Gemini."
    )
    parser.add_argument(
        "--1psid",
        dest="secure_1psid",
        default=os.environ.get("SECURE_1PSID", ""),
        help="__Secure-1PSID cookie value (or set SECURE_1PSID env var).",
    )
    parser.add_argument(
        "--1psidts",
        dest="secure_1psidts",
        default=os.environ.get("SECURE_1PSIDTS", ""),
        help="__Secure-1PSIDTS cookie value (or set SECURE_1PSIDTS env var).",
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("GEMINI_PROXY", None),
        help="Proxy URL (or set GEMINI_PROXY env var).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000).",
    )

    args = parser.parse_args()

    # Push into env so the lifespan handler picks them up
    if args.secure_1psid:
        os.environ["SECURE_1PSID"] = args.secure_1psid
    if args.secure_1psidts:
        os.environ["SECURE_1PSIDTS"] = args.secure_1psidts
    if args.proxy:
        os.environ["GEMINI_PROXY"] = args.proxy

    import uvicorn

    uvicorn.run(
        "gemini_webapi.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
