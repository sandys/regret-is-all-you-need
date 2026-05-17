"""Small console logger for Griddly command-line tools."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import TextIO


_COLORS = {
    "INFO": "\033[0;34m",
    "OK": "\033[0;32m",
    "WARN": "\033[1;33m",
    "ERROR": "\033[0;31m",
    "STEP": "\033[0;36m",
}
_RESET = "\033[0m"


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


@dataclass
class ConsoleLogger:
    """run_all_tasks.sh-style logger for Python CLIs."""

    stream: TextIO = sys.stderr
    use_color: bool | None = None
    show_time: bool | None = None

    def __post_init__(self) -> None:
        if self.use_color is None:
            color_default = self.stream.isatty() and "NO_COLOR" not in os.environ
            self.use_color = _env_flag("GRIDDLY_LOG_COLOR", color_default)
        if self.show_time is None:
            self.show_time = _env_flag("GRIDDLY_LOG_TIME", False)

    def _prefix(self, level: str) -> str:
        label = level.upper()
        if self.use_color:
            label_text = f"{_COLORS.get(label, '')}[{label}]{_RESET}"
        else:
            label_text = f"[{label}]"
        if not self.show_time:
            return label_text
        timestamp = datetime.now().strftime("%H:%M:%S")
        return f"{timestamp} {label_text}"

    def log(self, level: str, message: str) -> None:
        print(f"{self._prefix(level)} {message}", file=self.stream, flush=True)

    def info(self, message: str) -> None:
        self.log("INFO", message)

    def ok(self, message: str) -> None:
        self.log("OK", message)

    def warn(self, message: str) -> None:
        self.log("WARN", message)

    def error(self, message: str) -> None:
        self.log("ERROR", message)

    def step(self, message: str) -> None:
        self.log("STEP", message)
