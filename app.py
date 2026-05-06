"""
Hugging Face Spaces entry point.
Wraps the FastAPI app so HF Spaces can serve it via uvicorn.
"""

import uvicorn
from src.api.main import app  # noqa: F401 — imported for HF to discover

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
