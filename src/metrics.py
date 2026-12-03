"""Metrics: VQA accuracy, top-5 VQA accuracy and ANLS."""
from src.data import vqa_score


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def anls(prediction: str, answer: str, threshold: float = 0.5) -> float:
    """Similarity to the main answer; 0 when the normalized distance exceeds the threshold."""
    distance = levenshtein(prediction, answer) / max(len(prediction), len(answer), 1)
    return 1 - distance if distance <= threshold else 0.0


def row_scores(top5: list, answer: str, answers: list) -> dict:
    """Scores of one question, from its ranked predictions."""
    return {
        "v_acc": vqa_score(top5[0], answers),
        "v_acc_top5": max(vqa_score(p, answers) for p in top5),
        "anls": anls(top5[0], answer),
    }
