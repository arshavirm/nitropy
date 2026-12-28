"""Color-aware terminal messages for the Nitro command line."""

from __future__ import annotations

import os
import sys
from typing import TextIO

from colorama import Fore, Style, just_fix_windows_console


class Terminal:
    """Print concise status messages with portable, optional color."""

    def __init__(self, stream: TextIO | None = None, color: str = "auto") -> None:
        self.stream = stream or sys.stderr
        if color not in {"auto", "always", "never"}:
            raise ValueError(f"unknown color mode: {color}")
        self.use_color = color == "always" or (
            color == "auto"
            and self.stream.isatty()
            and os.environ.get("TERM", "") != "dumb"
            and "NO_COLOR" not in os.environ
        )
        if self.use_color:
            just_fix_windows_console()

    def _write(self, label: str, message: str, color: str) -> None:
        if self.use_color:
            label = f"{color}{label}{Style.RESET_ALL}"
        print(f"{label} {message}", file=self.stream)

    def info(self, message: str) -> None:
        self._write("info:", message, Fore.BLUE)

    def success(self, message: str) -> None:
        self._write("ok:", message, Fore.GREEN)

    def warning(self, message: str) -> None:
        self._write("warning:", message, Fore.YELLOW)

    def error(self, message: str) -> None:
        self._write("error:", message, Fore.RED)
