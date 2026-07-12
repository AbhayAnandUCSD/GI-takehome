"""A tiny, dependency-free web frontend for certgym.

`python -m certgym.web` boots a stdlib HTTP server that serves a single-page UI:
type a prompt -> the world is generated + certified -> its certified oracle
solution animates to a win -> click "Play" and drive the agent yourself.

The server is a thin wrapper over the exact `run_single` recipe in
`certgym.cli` (generate_and_certify -> engine -> record_actions/step); nothing in
the core library changes.
"""
