# The freeform backend behind abhayanand.com/bookofworlds.
#
# This exists because the key cannot live in a browser and the Python half of the
# harness cannot run in a static host or an edge function: the model draws ASCII,
# parse_freeform builds a Level, the 8-stage gate runs, a COMPLETE BFS proves the world
# solvable, then coherence ablates each mechanic and re-solves. That is CPU-bound work,
# and how much CPU it gets is the whole story — on a 0.1-CPU box a complex prompt took
# 4m15s and the proxy in front of it timed out long before the answer arrived. The Cloud
# Run service this targets asks for 2 vCPU, which is why that failure mode is gone.
FROM python:3.11-slim

# Run as a non-root user that owns the tree BEFORE anything is written into it — a
# root-owned WORKDIR means the spend ledger below cannot be written and every generation
# would die on a PermissionError.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# The dependency manifest alone first, so `pip install` is cached across code edits.
COPY --chown=user pyproject.toml README.md ./
COPY --chown=user certgym ./certgym

# EDITABLE on purpose, and it is load-bearing here: server.py resolves the static bundle
# as `Path(certgym/web/server.py).parents[2] / "web"`. Editable keeps the package rooted
# at /home/user/app, so that lands on the web/ copied below; a wheel install would root it
# in site-packages and the frontend would 404.
RUN pip install --no-cache-dir -e .

# The same static bundle GitHub Pages serves. It is 1.4 MB, and shipping it means the
# Cloud Run URL is a complete site on its own — frontend and /api/generate at one origin —
# instead of a bare API that looks broken when you open it. It is also the fallback if the
# Pages/Vercel path ever breaks.
COPY --chown=user web ./web

# `pip install -e .` ran as root and left a root-owned certgym.egg-info behind.
RUN chown -R user /home/user/app
USER user

# The durable spend ledger ($15/day, $300/month). It MUST outlive a single request:
# usage.cost() only counts calls the current process made, so without persistence a
# restart silently resets the cap to zero. A container filesystem is ephemeral, so a
# redeploy or a scale-to-zero still forgets — the cap survives requests within an
# instance's life, not beyond it. This is also why the service is pinned to
# --max-instances=1: two instances would mean two ledgers and two full daily caps.
# Documented rather than hidden; the monthly cap is the backstop.
ENV HOME=/home/user \
    CERTGYM_SPEND_FILE=/home/user/app/.spend.json \
    CERTGYM_DAILY_USD=15 \
    CERTGYM_MONTHLY_USD=300 \
    CERTGYM_CONCURRENCY=0 \
    OPENAI_MODEL=gpt-5.6-terra \
    PORT=7860 \
    PYTHONUNBUFFERED=1

# Cloud Run injects PORT (8080) and health-checks over the network, so read $PORT and
# bind 0.0.0.0 — the 127.0.0.1 default would be unreachable and every check would fail.
# The 7860 fallback keeps `docker run -p 7860:7860` working locally with no env set.
EXPOSE 7860
CMD python -m certgym.web --host 0.0.0.0 --port ${PORT:-7860}
