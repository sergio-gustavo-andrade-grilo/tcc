import os

from dotenv import load_dotenv

load_dotenv()

PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://localhost:9090") # TODO: multiple prometheus (one K8S and one HPC)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL")
CPU_RATE_WINDOW = os.environ.get("CPU_RATE_WINDOW", "1m")
MIN_POD_AGE_SECONDS = float(os.environ.get("MIN_POD_AGE_SECONDS", "120"))
REPORT_LOG_PATH = os.environ.get("REPORT_LOG_PATH", "data/processed/reports.jsonl")