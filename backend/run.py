"""
backend/run.py — Entry point for the FastAPI backend.
Run from the project root:
    python backend/run.py
Or with auto-reload for development:
    python backend/run.py --reload
"""
import sys
import argparse
from pathlib import Path

# Make sure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from config import settings


def main():
    parser = argparse.ArgumentParser(description="Quantum Drug Discovery API Server")
    parser.add_argument("--host",   default="0.0.0.0",  help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port",   default=8000, type=int, help="Port (default: 8000)")
    parser.add_argument("--reload", action="store_true",   help="Enable auto-reload (dev mode)")
    parser.add_argument("--workers",default=1,    type=int, help="Number of workers (prod only)")
    args = parser.parse_args()

    print(f"""
  ╔══════════════════════════════════════════════════════╗
  ║   Quantum Drug Discovery Platform  v{settings.APP_VERSION}          ║
  ║   http://{args.host}:{args.port}                          ║
  ║   Docs: http://{args.host}:{args.port}/docs                  ║
  ╚══════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "backend.api.main:app",
        host    = args.host,
        port    = args.port,
        reload  = args.reload,
        workers = 1 if args.reload else args.workers,
        log_level = settings.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
