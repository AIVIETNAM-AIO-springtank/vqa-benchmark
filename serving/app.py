"""VQA API. Run: VQA_CHECKPOINT=outputs/models/best_x.pt uvicorn serving.app:app"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from serving.predictor import BadImage, Predictor
from serving.schemas import Answer, Health, Prediction

MAX_BYTES = 5 * 1024 * 1024
MAX_BODY = MAX_BYTES + 64 * 1024  # room for the form fields around the file
MAX_QUESTION = 200
log = logging.getLogger("vqa")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(Path(os.environ["VQA_CHECKPOINT"]))
    yield


app = FastAPI(title="VQA benchmark API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def limit_body(request: Request, call_next):
    """Refuse large uploads before they are read. The length must be declared."""
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length header is required"}, status_code=411)
        if int(length) > MAX_BODY:
            return JSONResponse({"detail": "image is larger than 5 MB"}, status_code=413)
    return await call_next(request)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    log.exception("unexpected error", exc_info=error)
    return JSONResponse({"detail": "internal error"}, status_code=500)


@app.get("/health", response_model=Health)
def health(request: Request):
    predictor = request.app.state.predictor
    return Health(status="ok", model=predictor.name, num_answers=len(predictor.answers))


# Plain `def`: FastAPI runs it in a thread, so the model does not block the event loop.
@app.post("/v1/vqa/predict", response_model=Prediction)
def predict(request: Request, image: UploadFile = File(...), question: str = Form(...)):
    question = question.strip()
    if not question:
        raise HTTPException(400, "question is empty")
    if len(question) > MAX_QUESTION:
        raise HTTPException(400, f"question is longer than {MAX_QUESTION} characters")
    data = image.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "image is empty")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image is larger than 5 MB")
    predictor = request.app.state.predictor
    try:
        answers, latency = predictor.predict(data, question)
    except BadImage as error:
        raise HTTPException(400, str(error)) from error
    return Prediction(model=predictor.name, latency_ms=round(latency, 1),
                      answers=[Answer(answer=a, probability=round(p, 4)) for a, p in answers])
