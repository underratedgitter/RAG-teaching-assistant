.PHONY: start check eval help

# preflight.py needs only the standard library, so make check works before
# make start has created .venv.
PY := $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

help:
	@echo "make start   - set up .venv, check ffmpeg and Ollama, open the dashboard"
	@echo "make check   - check ffmpeg, Ollama and the models only"
	@echo "make eval    - measure retrieval on the synthetic question set in evals/"

start:
	./scripts/start.sh

check:
	$(PY) preflight.py

eval:
	$(PY) -m evals
