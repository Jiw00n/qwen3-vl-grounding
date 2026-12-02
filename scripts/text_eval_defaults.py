"""Defaults for Qwen3-VL-4B-Instruct text-only benchmark reproduction."""

import os

MODEL = os.environ.get("QWEN_TEXT_EVAL_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
BASE_URL = os.environ.get("QWEN_TEXT_EVAL_BASE_URL", "http://127.0.0.1:8002/v1")
API_KEY = os.environ.get("QWEN_TEXT_EVAL_API_KEY", "EMPTY")
CONCURRENCY = int(os.environ.get("QWEN_TEXT_EVAL_CONCURRENCY", "16"))
REQUEST_TIMEOUT = float(os.environ.get("QWEN_TEXT_EVAL_TIMEOUT", "1800"))
MAX_RETRIES = int(os.environ.get("QWEN_TEXT_EVAL_MAX_RETRIES", "3"))

# Qwen3-VL model-card "Text" generation hyperparameters.
TEXT_GENERATION = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 40,
    "repetition_penalty": 1.0,
    "presence_penalty": 2.0,
    "max_tokens": 32768,
}
