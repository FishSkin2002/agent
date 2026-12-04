"""Compatibility entry point for knowledge import."""

from utils.rag.import_knowledge import import_general, main

__all__ = ["import_general", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
