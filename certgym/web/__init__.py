"""A tiny, dependency-free web frontend for The Book of Worlds.

`python -m certgym.web` boots a stdlib HTTP server that serves a single-page UI:
type a prompt -> the world is generated + certified -> its certified oracle
solution animates to a win -> click "Play" and drive the agent yourself.

The server is a thin wrapper over the same freeform recipe the CLI uses
(generate_and_certify_freeform -> engine -> record_actions/step); nothing in
the core library changes.
"""
