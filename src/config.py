import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    timeout_sec: float = float(os.getenv("REQUEST_TIMEOUT_SEC", "30"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))
    evidence_min_score: float = float(os.getenv("EVIDENCE_MIN_SCORE", "0.25"))
    policies_dir: Path = PROJECT_ROOT / "data" / "policies"
    eval_path: Path = PROJECT_ROOT / "data" / "eval" / "cases.jsonl"


SETTINGS = Settings()
