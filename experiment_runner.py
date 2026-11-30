"""Pilot: compare JSON vs natural-language ARIMA evidence using local Ollama.

Python 3.9-compatible. Run beside evidence_builder.py in the PyCharm project.
The model never receives Python's reference answers.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen

from evidence_builder import build_reference_answers, render_natural_language_evidence


OLLAMA_URL: str = "http://localhost:11434"
MODEL_NAME: str = "qwen3:8b"
MODEL_OPTIONS: dict[str, object] = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 4096,
    "num_predict": 150,
}

SYSTEM_PROMPT: str = (
    "You are evaluating Python-generated temperature sensor evidence. "
    "Use only the supplied evidence. Do not invent measurements or events. "
    "A forecast error is actual temperature minus forecast temperature. "
    "A reading is flagged when its positive forecast error exceeds the threshold. "
    "Return ONLY a JSON object with exactly the keys Q1, Q2, Q3, "
    "each containing a number (no units or percent signs)."
)

QUESTIONS: str = (
    "Q1. How many readings were flagged by ARIMA?\n"
    "Q2. What percentage of analysed readings were flagged? Round to 2 decimal places.\n"
    "Q3. By how many degrees Celsius did the maximum forecast error exceed "
    "the detection threshold? Round to 4 decimal places."
)


def get_model_metadata() -> dict[str, str]:
    """Read the installed model digest and quantisation for reproducibility."""
    try:
        with urlopen(f"{OLLAMA_URL}/api/tags", timeout=15) as obj_Response:
            dict_Data: dict[str, Any] = json.load(obj_Response)
    except URLError as obj_Error:
        raise RuntimeError("Cannot reach Ollama. Open the Ollama app first.") from obj_Error

    for dict_Model in dict_Data.get("models", []):
        if dict_Model.get("name") == MODEL_NAME or dict_Model.get("model") == MODEL_NAME:
            return {
                "digest": str(dict_Model.get("digest", "unknown")),
                "quantization": str(
                    dict_Model.get("details", {}).get("quantization_level", "unknown")
                ),
            }

    raise RuntimeError(f"{MODEL_NAME} is not installed. Run: ollama pull {MODEL_NAME}")


def call_ollama(str_Evidence: str) -> str:
    """Request one independent, non-streaming response from the local model."""
    str_UserPrompt: str = f"EVIDENCE:\n{str_Evidence}\n\nQUESTIONS:\n{QUESTIONS}"

    dict_RequestBody: dict[str, object] = {
        "model": MODEL_NAME,
        "stream": False,
        "think": False,
        "format": "json",
        "options": MODEL_OPTIONS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str_UserPrompt},
        ],
    }

    obj_Request: Request = Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(dict_RequestBody).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(obj_Request, timeout=300) as obj_Response:
            dict_Response: dict[str, Any] = json.load(obj_Response)
    except URLError as obj_Error:
        raise RuntimeError("Ollama request failed. Check that the app is running.") from obj_Error

    return str(dict_Response["message"]["content"])


def is_correct(str_Question: str, obj_Answer: object, obj_Reference: object) -> bool:
    """Grade a numeric answer, using the benchmark's specified precision."""
    if isinstance(obj_Answer, bool) or not isinstance(obj_Answer, (int, float)):
        return False
    if str_Question == "Q1":
        return float(obj_Answer) == float(obj_Reference)
    int_Places: int = 2 if str_Question == "Q2" else 4
    return round(float(obj_Answer), int_Places) == float(obj_Reference)


def main() -> None:
    pth_DataDir: Path = Path(__file__).resolve().parent / "data"
    pth_Evidence: Path = pth_DataDir / "arima_evidence.json"
    pth_Results: Path = pth_DataDir / "llm_experiment_results.csv"

    with pth_Evidence.open("r", encoding="utf-8") as obj_File:
        dict_Evidence: dict[str, object] = json.load(obj_File)

    dict_Reference: dict[str, object] = build_reference_answers(dict_Evidence)
    dict_Metadata: dict[str, str] = get_model_metadata()
    str_RunTime: str = datetime.now(timezone.utc).isoformat()

    dict_Representations: dict[str, str] = {
        "json": json.dumps(dict_Evidence, indent=2, ensure_ascii=False),
        "natural_language": render_natural_language_evidence(dict_Evidence),
    }
    lst_Results: list[dict[str, object]] = []

    for str_Representation, str_Evidence in dict_Representations.items():
        print(f"\nRunning: {str_Representation} ({MODEL_NAME})")
        str_RawResponse: str = call_ollama(str_Evidence)
        print("Model response:", str_RawResponse)

        dict_Answers: dict[str, object] = {}
        str_ParseError: Optional[str] = None
        try:
            obj_Parsed: object = json.loads(str_RawResponse)
            if not isinstance(obj_Parsed, dict):
                raise ValueError("Model response was not a JSON object")
            dict_Answers = obj_Parsed
        except (json.JSONDecodeError, ValueError) as obj_Error:
            str_ParseError = str(obj_Error)

        dict_Scores: dict[str, bool] = {
            str_Q: is_correct(str_Q, dict_Answers.get(str_Q), dict_Reference[str_Q])
            for str_Q in ("Q1", "Q2", "Q3")
        }
        int_Score: int = sum(dict_Scores.values())
        print(f"Score: {int_Score}/3", dict_Scores)

        lst_Results.append({
            "run_time_utc": str_RunTime,
            "representation": str_Representation,
            "model": MODEL_NAME,
            "model_digest": dict_Metadata["digest"],
            "quantization": dict_Metadata["quantization"],
            "options": json.dumps(MODEL_OPTIONS),
            "system_prompt": SYSTEM_PROMPT,
            "questions": QUESTIONS,
            "evidence": str_Evidence,
            "raw_response": str_RawResponse,
            "parse_error": str_ParseError or "",
            "Q1_answer": dict_Answers.get("Q1"),
            "Q2_answer": dict_Answers.get("Q2"),
            "Q3_answer": dict_Answers.get("Q3"),
            "Q1_correct": dict_Scores["Q1"],
            "Q2_correct": dict_Scores["Q2"],
            "Q3_correct": dict_Scores["Q3"],
            "score_out_of_3": int_Score,
            "reference_answers": json.dumps(dict_Reference),
        })

    pth_DataDir.mkdir(parents=True, exist_ok=True)
    bol_FileExists: bool = pth_Results.exists()
    with pth_Results.open("a", encoding="utf-8", newline="") as obj_File:
        obj_Writer: csv.DictWriter = csv.DictWriter(
            obj_File, fieldnames=list(lst_Results[0].keys())
        )
        if not bol_FileExists:
            obj_Writer.writeheader()
        obj_Writer.writerows(lst_Results)

    print(f"\nExperiment results saved: {pth_Results}")
    print("This is a pilot, not a generalisable comparison of evidence formats.")


if __name__ == "__main__":
    main()
