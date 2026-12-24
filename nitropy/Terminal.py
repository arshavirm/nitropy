"""Small terminal formatting helpers used by the Nitro command line tools."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import TextIO


@dataclass(frozen=True)
class _Palette:
    reset: str = "\x1b[0m"
    red: str = "\x1b[31m"
    yellow: str = "\x1b[33m"
    green: str = "\x1b[32m"
    blue: str = "\x1b[34m"


class Terminal:
    """Print concise, optionally colored status messages."""

    _colors = _Palette()

    def __init__(self, stream: TextIO | None = None, color: str = "auto") -> None:
        self.stream = stream or sys.stderr
        if color not in {"auto", "always", "never"}:
            raise ValueError(f"unknown color mode: {color}")
        self.use_color = (
            color == "always"
            or (color == "auto" and self.stream.isatty()
                and os.environ.get("TERM", "") != "dumb"
                and "NO_COLOR" not in os.environ)
        )

    def _write(self, label: str, message: str, color: str) -> None:
        if self.use_color:
            label = f"{color}{label}{self._colors.reset}"
        print(f"{label} {message}", file=self.stream)

    def info(self, message: str) -> None:
        self._write("info:", message, self._colors.blue)

    def success(self, message: str) -> None:
        self._write("ok:", message, self._colors.green)

    def warning(self, message: str) -> None:
        self._write("warning:", message, self._colors.yellow)

    def error(self, message: str) -> None:
        self._write("error:", message, self._colors.red)
