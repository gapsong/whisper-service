"""HTTP API for push-to-talk dictation clients such as mac-voice-dictation.

Any client that speaks this contract works against this server by changing
only its server URL.

    GET  /health      -> {"model", "state", "ready"}     state: sleeping | ready
    POST /start       -> same body; starts loading the model, never blocks
    POST /transcribe  -> body: 16 kHz mono 16-bit WAV, header X-Language: de|en|auto
                         (or 2 channels mic + system output with the header
                         X-Echo-Reference: system-output, see app/echo.py)
                      <- {"text", "language", "ms", "echo"}
    GET  /dictionary  -> {"words": [...], "replacements": {...}}
    PUT  /dictionary  -> body: {"words": [...], "replacements": {...}}
                      <- normalized dictionary (saved immediately)

While the model is still loading, /transcribe answers 503. Both clients poll
/health after /start and also retry 500/503, so a cold start just works.

If the client sent what the Mac played, that music is first subtracted from
the mic (app/echo.py). Before whisper runs, the recording is cut down to the parts with speech
(app/vad.py). A recording without speech gets {"text": ""} at once, even while
the model sleeps - otherwise whisper would answer it with "Vielen Dank.".

`state` is only ever "sleeping" or "ready": the Mac client decodes it into a
two-value enum, so "loading" is reported as "sleeping" with ready=false.
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.audio import AudioError, decode_wav
from app.echo import subtract_reference
from app.dictionary import (
    DEFAULT_DICTIONARY_PATH,
    DictionaryData,
    DictionaryStore,
    DictionaryValidationError,
)
from app.engine import READY, SLEEPING, Backend, Engine, NotReady
from app.model_source import DEFAULT_MODEL
from app.vad import keep_speech, warm_up

DEFAULT_IDLE_UNLOAD_SECONDS = 30 * 60


class DictionaryPayload(BaseModel):
    words: list[str] = Field(default_factory=list)
    replacements: dict[str, str] = Field(default_factory=dict)


def create_app(
    backend: Backend,
    model_name: str,
    idle_unload_seconds: float,
    dictionary_store: Optional[DictionaryStore] = None,
) -> FastAPI:
    engine = Engine(backend, idle_unload_seconds)
    store = dictionary_store if dictionary_store is not None else DictionaryStore(None)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        engine.shutdown()

    app = FastAPI(title="whisper-service", lifespan=lifespan)

    def health_body(state: str) -> dict:
        is_ready = state == READY
        return {"model": model_name, "state": READY if is_ready else SLEEPING, "ready": is_ready}

    @app.get("/health")
    def health() -> dict:
        return health_body(engine.state)

    @app.post("/start")
    def start() -> dict:
        return health_body(engine.start())

    @app.get("/dictionary")
    def get_dictionary() -> dict:
        return store.load().to_dict()

    @app.put("/dictionary")
    def put_dictionary(payload: DictionaryPayload):
        try:
            normalized = DictionaryData.normalize(payload.words, payload.replacements)
        except DictionaryValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        saved = store.save(normalized)
        return saved.to_dict()

    @app.post("/transcribe")
    async def transcribe(
        request: Request,
        x_language: Optional[str] = Header(default=None),
        x_echo_reference: Optional[str] = Header(default=None),
    ):
        language = None if x_language in (None, "", "auto") else x_language
        try:
            recording = decode_wav(await request.body(), x_echo_reference)
        except AudioError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        started = time.monotonic()
        # Off the event loop: echo cancellation takes ~100 ms for 25 s of
        # audio, the VAD a few ms per second. The music goes first, so the VAD
        # and whisper only ever see the cleaned mic.
        mic, echo = await run_in_threadpool(subtract_reference, recording.mic, recording.reference)
        speech = await run_in_threadpool(keep_speech, mic)
        if speech.size == 0:
            elapsed_ms = round((time.monotonic() - started) * 1000)
            return {"text": "", "language": language, "ms": elapsed_ms, "echo": echo.to_dict()}

        dictionary = store.load()
        try:
            # Wait for the worker in a thread, so /health polls stay responsive.
            result = await run_in_threadpool(
                engine.transcribe, speech, language, dictionary.initial_prompt()
            )
        except NotReady:
            return JSONResponse(status_code=503, content={"detail": "model is loading, retry"})
        text = dictionary.apply_replacements(result["text"])
        elapsed_ms = round((time.monotonic() - started) * 1000)
        return {"text": text, "language": result["language"], "ms": elapsed_ms, "echo": echo.to_dict()}

    return app


def create_default_app() -> FastAPI:
    """Entry point for uvicorn (`--factory app.server:create_default_app`)."""
    from app.mlx_backend import MlxWhisperBackend

    # uvicorn configures only its own loggers. Without a root handler the
    # per-request decode line (app.mlx_backend, INFO, numbers only) would
    # never reach the server log; other libraries stay at WARNING.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)
    model = os.environ.get("WHISPER_MODEL", DEFAULT_MODEL)
    idle = float(os.environ.get("WHISPER_IDLE_UNLOAD_SECONDS", DEFAULT_IDLE_UNLOAD_SECONDS))
    dict_env = os.environ.get("WHISPER_DICTIONARY_PATH")
    dict_path = Path(dict_env).expanduser() if dict_env else DEFAULT_DICTIONARY_PATH
    warm_up()
    return create_app(MlxWhisperBackend(model), model, idle, DictionaryStore(dict_path))
