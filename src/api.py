"""FastAPI server & embeddable middleware demo for PromptShield AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.sanitizer import SAMPLE_ATTACKS, PromptShieldInspector

app = FastAPI(
    title="PromptShield AI Firewall API",
    description="Real-time, on-device prompt injection, jailbreak, indirect RAG hijack, and PII/secret exfiltration firewall for LLM agents.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

inspector = PromptShieldInspector()


class InspectRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=20000, description="Prompt, user message, or RAG document chunk to inspect")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_fitted": inspector.model.is_fitted_}


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    return {
        "model_type": "TF-IDF (1-2 grams, sublinear TF) + Balanced L2 Multinomial Logistic Regression (4 classes)",
        "metrics": inspector.model.metrics_,
    }


@app.get("/api/samples")
def samples() -> list[dict[str, str]]:
    return SAMPLE_ATTACKS


@app.post("/api/inspect")
def inspect_prompt(req: InspectRequest) -> dict[str, Any]:
    if len(req.text.strip()) < 3:
        raise HTTPException(status_code=422, detail="Input must be at least 3 characters.")
    return inspector.inspect(req.text)


DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
if DOCS_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="frontend")
