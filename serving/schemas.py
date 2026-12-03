"""Response models of the API."""
from pydantic import BaseModel


class Answer(BaseModel):
    answer: str
    probability: float


class Prediction(BaseModel):
    model: str
    answers: list[Answer]
    latency_ms: float


class Health(BaseModel):
    status: str
    model: str
    num_answers: int
