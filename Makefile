.PHONY: start check help

# preflight.py needs only the standard library, so make check works before
# make start has created .venv.
PY := $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

help:
	@echo "make start   - set up .venv, check ffmpeg and Ollama, open the dashboard"
	@echo "make check   - check ffmpeg, Ollama and the models only"

start:
	./scripts/start.sh

check:
	$(PY) preflight.py
