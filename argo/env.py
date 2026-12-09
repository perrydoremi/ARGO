"""Settings of the checkout: a name is read from the environment, else from ``.env`` at the project root (``NAME=value``
lines). Standard library only."""
import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def setting(name: str) -> str | None:
    """The value of ``name``: the environment's when set and not empty, else the one of ``.env``, else None."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            value = value.strip().strip("\"'")
            if sep and key.strip() == name and value:
                return value
    return None
