"""
API Server Entry Point
======================
Run with:
  python main.py
  
Or directly with uvicorn:
  uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
"""

import uvicorn

from src.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "src.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level="info",
    )
