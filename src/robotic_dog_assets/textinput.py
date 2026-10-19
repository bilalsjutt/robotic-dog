"""Typed commands from the terminal, read on a background thread.

The 50 Hz loop never blocks on input: lines go into a queue and the loop drains
it once per tick. Supported (PHASES.md 4.4):

  go to <place>   stop   where am i   list places   help
"""

import queue
import re
import sys
import threading

HELP = "commands: go to <place> | stop | where am i | list places | help"


def parse(line: str) -> tuple[str, str] | None:
    """('goto', place) / ('stop', '') / ('where', '') / ('list', '') / ('help', '')."""
    text = re.sub(r"\s+", " ", line.strip().lower())
    if not text:
        return None
    match = re.fullmatch(r"(?:go ?to|goto|go) (?:the )?(.+)", text)
    if match:
        return "goto", match.group(1).replace(" ", "_")
    if text in ("stop", "halt", "cancel"):
        return "stop", ""
    if text in ("where am i", "where am i?", "where"):
        return "where", ""
    if text in ("list places", "list", "places"):
        return "list", ""
    if text in ("help", "?"):
        return "help", ""
    return "unknown", text


class TextCommands:
    def __init__(self, stream=None):
        self._stream = stream or sys.stdin
        self._queue: queue.Queue = queue.Queue()
        if self._stream is not None and self._stream.isatty():
            threading.Thread(target=self._read, daemon=True).start()
            self.enabled = True
        else:
            self.enabled = False  # No terminal (e.g. piped or under tests).

    def _read(self) -> None:
        for line in self._stream:
            command = parse(line)
            if command is not None:
                self._queue.put(command)

    def poll(self) -> list[tuple[str, str]]:
        commands = []
        while True:
            try:
                commands.append(self._queue.get_nowait())
            except queue.Empty:
                return commands
