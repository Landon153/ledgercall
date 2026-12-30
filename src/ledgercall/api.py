"""Local-only API and browser demo."""

from importlib.resources import files
from threading import Lock

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from .ledger import answer


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=300)


def create_app(router) -> FastAPI:
    app = FastAPI(title="LedgerCall")
    inference = Lock()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return files("ledgercall").joinpath("index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.post("/query")
    def query(payload: Query):
        with inference:
            return answer(payload.question, router)

    return app
