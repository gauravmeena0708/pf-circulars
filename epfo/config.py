# config.py

import os

import torch
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN")
# When set, shared answers go straight to Groq and HF_TOKEN is not used for them.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
HF_INFERENCE_PROVIDER = os.environ.get("HF_INFERENCE_PROVIDER", "groq")

# Multilingual, so a question in Hindi also finds circulars written in English. After changing the
# model, rebuild every vector with scripts/rebuild_vectors.py; the index records which model made it.
EMBEDDING_MODEL_NAME = 'intfloat/multilingual-e5-small'
# E5 models were trained with these markers and rank poorly without them.
EMBEDDING_QUERY_PREFIX = 'query: '
EMBEDDING_PASSAGE_PREFIX = 'passage: '

if torch.cuda.is_available():
    EMBEDDING_DEVICE = "cuda"
elif torch.backends.mps.is_available():
    EMBEDDING_DEVICE = "mps"
else:
    EMBEDDING_DEVICE = "cpu"


# LLM
LLM_REPO_ID = os.environ.get("LLM_REPO_ID", "openai/gpt-oss-20b")
LLM_TASK = os.environ.get("LLM_TASK", "conversational")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
LLM_MAX_NEW_TOKENS = int(os.environ.get("LLM_MAX_NEW_TOKENS", "1024"))
# Reasoning models (gpt-oss) spend max_new_tokens on hidden reasoning before
# answering; "low" keeps that small. Set to "" for non-reasoning models.
LLM_REASONING_EFFORT = os.environ.get(
    "LLM_REASONING_EFFORT", "low" if LLM_REPO_ID.startswith("openai/gpt-oss") else ""
).strip()

# Re-ranking & Hybrid Retrieval Model
CROSS_ENCODER_MODEL_NAME = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
TOP_N_INITIAL_RETRIEVAL = 20
USE_HYBRID_RETRIEVAL = True
BM25_TOP_K = 40
DENSE_TOP_K = 40
RRF_K = 60
CONFIDENCE_GATE_ENABLED = (
    os.environ.get("CONFIDENCE_GATE_ENABLED", "true").strip().lower() not in ("false", "0", "no")
)  # Skip CrossEncoder re-ranking when dense and sparse retrieval already agree on the top document; set to "false" to disable without a code change

# Chunking Configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Shared LLM Rate Limiting
# Protects the server-side key (GROQ_API_KEY or HF_TOKEN) from being exhausted by
# concurrent users. A session that supplies its own Hugging Face token
# draws on that user's own account/budget instead, so it is not
# subject to this limit. Set LLM_RATE_LIMIT_MAX_REQUESTS to 0 to disable.
LLM_RATE_LIMIT_MAX_REQUESTS = int(os.environ.get("LLM_RATE_LIMIT_MAX_REQUESTS", "10"))
LLM_RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("LLM_RATE_LIMIT_WINDOW_SECONDS", "60"))

DEFAULT_INDEX_DIR = "vector_store"
DEFAULT_INDEX_NAME = "faiss_index"  # The FAISS index file itself
TOP_N_RETRIEVAL = 5  # Number of relevant chunks to retrieve

# --- Logging ---
LOG_LEVEL = "INFO"  # e.g., DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'


def answers_configured():
    """True when the server can generate answers without a visitor's own token."""
    return bool(GROQ_API_KEY or HF_TOKEN)
