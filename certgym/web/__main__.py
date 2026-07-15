"""`python -m certgym.web` — boot the local web UI.

Serves the static frontend and the freeform LLM backend (/api/generate) at one
origin. Generation is LLM-only, so set OPENAI_API_KEY (in .env) to generate.

    python -m certgym.web
    python -m certgym.web --port 8000
"""

from __future__ import annotations

import argparse

from ..config import RunConfig
from .server import serve


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="certgym.web", description="Local certgym web UI.")
    p.add_argument("--port", type=int, default=8000, help="port to listen on (default 8000)")
    p.add_argument("--host", default="127.0.0.1", help="host to bind (default 127.0.0.1)")
    args = p.parse_args(argv)

    have_key = bool(RunConfig().api_key())
    print(f"generation backend: {'freeform LLM (key detected)' if have_key else 'NO API KEY — set OPENAI_API_KEY to generate'}")
    serve(port=args.port, host=args.host)


if __name__ == "__main__":
    main()
