import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


DATA_DIR = project_path(os.getenv("APP_DATA_DIR", "data/runtime"))
os.environ["HF_HOME"] = str(project_path(os.getenv("HF_HOME", ".cache/huggingface")))
CORPUS_ID = "ukm_public"
MODEL_ID = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEEPSEEK_MODEL = "deepseek-flash"
TOP_K = 5
CHUNK_TOKENS = 512
CHUNK_TARGET = 400
CHUNK_OVERLAP = 64
MAX_FILE_SIZE = 25 * 1024 * 1024
