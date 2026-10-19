"""Push-to-talk microphone recording to a 16 kHz mono WAV.

Uses the system recorder (PipeWire's pw-record, else ALSA's arecord) as a child
process: start on button press, SIGINT on release so it finishes the WAV header.
Nothing listens while the button is up (PHASES.md 5.1: no always-on listening).
"""

import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

MIN_SECONDS = 0.3  # Shorter presses are treated as accidental.
MAX_SECONDS = 15.0  # Recording stops by itself after this.
_BYTES_PER_SECOND = 16000 * 2

_COMMANDS = {
    "pw-record": ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16"],
    "arecord": ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "wav"],
}


class Recorder:
    def __init__(self, directory: Path | None = None):
        self.tool = next((name for name in _COMMANDS if shutil.which(name)), None)
        self._dir = Path(directory or tempfile.mkdtemp(prefix="robodog-voice-"))
        self._process: subprocess.Popen | None = None
        self._path: Path | None = None
        self._started = 0.0

    @property
    def available(self) -> bool:
        return self.tool is not None

    @property
    def recording(self) -> bool:
        return self._process is not None

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started if self.recording else 0.0

    def start(self) -> bool:
        if not self.available or self.recording:
            return False
        self._path = self._dir / f"talk-{time.monotonic_ns()}.wav"
        self._process = subprocess.Popen(
            [*_COMMANDS[self.tool], str(self._path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._started = time.monotonic()
        return True

    def stop(self) -> Path | None:
        """Finish recording; the WAV path, or None if too short or it failed."""
        if not self.recording:
            return None
        process, path, self._process = self._process, self._path, None
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if not path.exists() or path.stat().st_size < 44 + MIN_SECONDS * _BYTES_PER_SECOND:
            path.unlink(missing_ok=True)
            return None
        return path
