import os
from dotenv import load_dotenv
load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
DEFAULT_BACKLOG_PATH = os.getenv("BACKLOG_PATH", "data/existing_backlog.json")
DEFAULT_OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
TOP_K_RELATED_ITEMS = int(os.getenv("TOP_K_RELATED_ITEMS", "3"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
