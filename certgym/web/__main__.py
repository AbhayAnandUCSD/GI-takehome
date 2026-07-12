"""`python -m certgym.web` — boot the local web UI.

    python -m certgym.web                 # auto: offline unless OPENAI_API_KEY is set
    python -m certgym.web --port 8000
    python -m certgym.web --offline        # force the no-API deterministic path
"""

from __future__ import annotations

import argparse

from ..config import RunConfig
from .server import serve


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="certgym.web", description="Local certgym web UI.")
    p.add_argument("--port", type=int, default=8000, help="port to listen on (default 8000)")
    p.add_argument("--host", default="127.0.0.1", help="host to bind (default 127.0.0.1)")
    p.add_argument("--offline", action="store_true",
                   help="force offline (deterministic mock generator, no API key)")
    args = p.parse_args(argv)

    # The offline flag here only affects the console hint; each request carries its
    # own offline toggle from the UI. Default the UI to whatever the environment
    # implies (offline when there's no key).
    auto_offline = RunConfig().offline
    mode = "offline (mock generator)" if (args.offline or auto_offline) else "LLM"
    print(f"generator default: {mode}")
    serve(port=args.port, host=args.host)


if __name__ == "__main__":
    main()
