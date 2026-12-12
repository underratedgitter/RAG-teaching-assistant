"""Compatibility alias: the module lives in rag_assistant.media."""
import sys

from rag_assistant import media

sys.modules[__name__] = media
