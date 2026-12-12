"""Memplex -- multi-agent memory system.

Primary entry point::

    from memplex import MemplexService

    svc = MemplexService()
    result = svc.query("登录函数在哪")

CLI usage::

    memplex query "search text"
    memplex write --text "content"
    memplex health
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memplex.core import CoreEngine
    from memplex.service import MemplexService

__all__ = ["CoreEngine", "MemplexService", "main"]


def __getattr__(name: str) -> Any:
    """Load public classes on demand so data-only tools stay lightweight."""
    if name == "CoreEngine":
        from memplex.core import CoreEngine

        globals()[name] = CoreEngine
        return CoreEngine
    if name == "MemplexService":
        from memplex.service import MemplexService

        globals()[name] = MemplexService
        return MemplexService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))


def main() -> None:
    """CLI entry point for ``memplex`` command.

    Delegates to :func:`memplex.adapters.cli.main`.
    """
    import sys

    from memplex.adapters.cli import main as cli_main

    sys.exit(cli_main())
