"""The one version the package, its certificates and its envelopes report."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

ADAPTER = "mantra-pharmpy"
try:
    ADAPTER_VERSION = version(ADAPTER)
except PackageNotFoundError:  # imported from a source tree that was never installed
    import tomllib
    from pathlib import Path

    ADAPTER_VERSION = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
