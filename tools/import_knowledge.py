"""Compatibility entry point for knowledge import."""

from utils.rag.import_knowledge import import_general, import_litsearch, main

__all__ = ["import_general", "import_litsearch", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
