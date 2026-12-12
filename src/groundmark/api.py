import json
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import Field, field_validator

from groundmark.client import RunError, start_events
from groundmark.config import MAX_QUESTION_CHARS
from groundmark.evidence import load_cross_encoder
from groundmark.metrics import RunMetrics
from groundmark.models import Progress, ResearchResult
from groundmark.research import Options, ResearchFailure, ResearchRunner


class ResearchRequest(Options):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question is empty")
        return value

    def options(self) -> Options:
        return Options.model_validate(self.model_dump(exclude={"question"}))


def _sse(events):
    for event in events:
        if isinstance(event, Progress):
            name, data = "progress", event.model_dump_json()
        elif isinstance(event, ResearchResult):
            name, data = "result", event.model_dump_json()
        elif isinstance(event, RunError):
            name, data = "error", json.dumps({"kind": event.kind})
        yield f"event: {name}\ndata: {data}\n\n"


def create_app(runner: ResearchRunner | None = None) -> FastAPI:
    runner = runner or ResearchRunner()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        settings = getattr(runner, "settings", None)
        if settings is not None and settings.reranker == "cross-encoder":
            load_cross_encoder()
        yield

    app = FastAPI(title="Groundmark", lifespan=lifespan)
    active = Lock()
    metrics = RunMetrics()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        return JSONResponse({"detail": {"kind": "invalid_request"}}, status_code=422)

    def take_slot():
        if not active.acquire(blocking=False):
            raise HTTPException(status_code=503, detail={"kind": "busy"})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics")
    def prometheus():
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/research", response_model=ResearchResult)
    def research(request: ResearchRequest):
        take_slot()
        try:
            result = runner.run(request.question, request.options())
            metrics.record(result)
            return result
        except ResearchFailure as error:
            raise HTTPException(status_code=503, detail={"kind": str(error)}) from None
        except Exception:
            raise HTTPException(status_code=500, detail={"kind": "internal"}) from None
        finally:
            active.release()

    @app.post("/research/stream")
    def research_stream(request: ResearchRequest):
        take_slot()
        try:
            events = start_events(
                runner,
                request.question,
                request.options(),
                on_complete=active.release,
                on_result=metrics.record,
            )
        except RuntimeError:
            active.release()
            raise HTTPException(status_code=500, detail={"kind": "internal"}) from None
        return StreamingResponse(
            _sse(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
