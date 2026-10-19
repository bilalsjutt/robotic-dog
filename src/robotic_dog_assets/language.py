"""Natural-language instructions -> a validated action list (PHASES.md, Phase 5).

The top layer of the stack. An LLM reads the instruction and must answer through
one tool call whose arguments follow a fixed schema; it never writes free text
that gets acted on. Whatever it returns is then validated here:

  goto(location)   location must be one of the known places
  stop()
  wait(seconds)    0 < seconds <= MAX_WAIT
  say(text)        shown on the HUD, nothing else

Nothing else is accepted: no velocities, coordinates or code. An unknown place
rejects the whole plan with a message rather than being swapped for a close one.

When there is no API key, or the network call fails or times out, a crude keyword
matcher over the place names takes over so the demo keeps working offline.

Network calls run on a worker thread with a hard deadline; the 50 Hz loop only
submits jobs and polls for results.
"""

import concurrent.futures
import dataclasses
import json
import queue
import re
import threading
from pathlib import Path

from robotic_dog_assets import config

ACTIONS = ("goto", "stop", "wait", "say")
MAX_WAIT = 30.0  # s
MAX_ACTIONS = 8
MAX_SAY = 120  # characters

_STOP_WORDS = ("stop", "halt", "cancel", "abort", "freeze")
_BACK_WORDS = ("come back", "go back", "return", "back here", "back to where")


@dataclasses.dataclass(frozen=True)
class Action:
    kind: str
    place: str = ""
    seconds: float = 0.0
    text: str = ""

    def __str__(self) -> str:
        if self.kind == "goto":
            return f"goto {self.place}"
        if self.kind == "wait":
            return f"wait {self.seconds:g}s"
        if self.kind == "say":
            return f'say "{self.text}"'
        return self.kind


class PlanError(ValueError):
    """The instruction could not be turned into a safe plan; str() says why."""


def normalise_place(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name).strip().lower())
    name = re.sub(r"^the ", "", name)
    return name.replace(" ", "_")


def validate(raw_actions, places) -> list[Action]:
    """Check the LLM's raw action dicts against the whitelist; raise PlanError."""
    if not isinstance(raw_actions, list) or not raw_actions:
        raise PlanError("no actions in the plan")
    if len(raw_actions) > MAX_ACTIONS:
        raise PlanError(f"plan too long ({len(raw_actions)} actions, max {MAX_ACTIONS})")
    actions = []
    for raw in raw_actions:
        if not isinstance(raw, dict):
            raise PlanError(f"malformed action {raw!r}")
        kind = raw.get("action")
        if kind not in ACTIONS:
            raise PlanError(f"action '{kind}' is not allowed")
        if kind == "goto":
            place = normalise_place(raw.get("location", ""))
            if place not in places:
                raise PlanError(
                    f"I don't know a place called '{raw.get('location', '')}'. "
                    f"Known places: {', '.join(places)}"
                )
            actions.append(Action("goto", place=place))
        elif kind == "wait":
            seconds = raw.get("seconds")
            if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
                raise PlanError("wait needs a number of seconds")
            if not 0 < seconds <= MAX_WAIT:
                raise PlanError(f"wait must be between 0 and {MAX_WAIT:g} s")
            actions.append(Action("wait", seconds=float(seconds)))
        elif kind == "say":
            text = str(raw.get("text", "")).strip()
            if not text:
                raise PlanError("say needs some text")
            actions.append(Action("say", text=text[:MAX_SAY]))
        else:
            actions.append(Action("stop"))
    return actions


def keyword_plan(text: str, places, here: str) -> list[Action]:
    """Offline fallback: place names in the order spoken; 'come back' = here."""
    text = " " + re.sub(r"[^a-z0-9 ]+", " ", text.lower()) + " "
    hits = []
    for name in places:
        for alias in {name, name.replace("_", " ")}:
            for match in re.finditer(rf" {re.escape(alias)} ", text):
                hits.append((match.start(), name))
    for word in _BACK_WORDS:
        for match in re.finditer(rf" {word} ", text):
            hits.append((match.start(), here))
    if not hits:
        if any(f" {word} " in text for word in _STOP_WORDS):
            return [Action("stop")]
        raise PlanError(f"no known place heard. Known places: {', '.join(places)}")
    hits.sort()
    actions = []
    for _, name in hits:
        if not actions or actions[-1].place != name:
            actions.append(Action("goto", place=name))
    return actions[:MAX_ACTIONS]


# --- LLM ----------------------------------------------------------------------------

PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_plan",
        "description": "Submit the robot dog's actions for the instruction, in order.",
        "parameters": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "maxItems": MAX_ACTIONS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": list(ACTIONS)},
                            "location": {
                                "type": "string",
                                "description": "goto only: a known place name",
                            },
                            "seconds": {
                                "type": "number",
                                "description": f"wait only: 0 to {MAX_WAIT:g}",
                            },
                            "text": {
                                "type": "string",
                                "description": "say only: a short sentence",
                            },
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["actions"],
            "additionalProperties": False,
        },
    },
}


def system_prompt(places, here: str, busy: str) -> str:
    return (
        "You control a robot dog in a two-room apartment by calling submit_plan. "
        "You only choose where it goes; it finds its own way and avoids obstacles.\n"
        f"Known places: {', '.join(places)}.\n"
        f"The robot is now at or near: {here}.\n"
        f"Currently: {busy or 'idle'}. A new instruction replaces the current plan.\n"
        "Rules:\n"
        "- Allowed actions: goto(location), stop(), wait(seconds), say(text).\n"
        "- Use place names exactly as listed (living room -> living_room).\n"
        "- If the person names a place that is not in the list, still emit goto with "
        "the word they used. Never substitute a different known place.\n"
        f"- 'Come back' or 'return' means goto {here}.\n"
        "- 'Stop' or 'cancel' alone means a single stop().\n"
        f"- wait is at most {MAX_WAIT:g} seconds.\n"
        "- For greetings or questions, reply with one short say(text).\n"
    )


def whisper_prompt(places) -> str:
    return ", ".join(p.replace("_", " ") for p in places)


def is_prompt_echo(transcript: str, places) -> bool:
    """Whisper given noise or silence tends to return its prompt, or a piece of it.

    An echo uses only prompt words and either names no place ("Places and") or
    recites several. "kitchen" or "bedroom then kitchen" are real instructions.
    """
    words = re.findall(r"[a-z]+", transcript.lower())
    vocabulary = set(re.findall(r"[a-z]+", whisper_prompt(places).lower()))
    vocabulary |= {"robot", "dog", "places", "and", "then", "the"}
    if not words or not set(words) <= vocabulary:
        return False
    named = {p for p in places if p.replace("_", " ") in " ".join(words)}
    return len(named) == 0 or len(named) >= 3


class GroqClient:
    """Whisper transcription and tool-call planning over Groq's OpenAI-style API."""

    def __init__(self, api_key: str, transport=None):
        import httpx

        self._http = httpx.Client(
            base_url=config.GROQ_BASE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=config.NETWORK_TIMEOUT,
            transport=transport,
        )

    def warm_up(self) -> None:
        """Open the connection (DNS, TLS) now, so the first command does not pay
        for it: on a slow link that alone took the first Whisper call past the
        timeout."""
        try:
            self._http.get("/models")
        except Exception:
            pass  # Offline: the first real call will report it.

    def transcribe(self, wav_path: Path, places) -> str:
        response = self._http.post(
            "/audio/transcriptions",
            files={"file": (wav_path.name, wav_path.read_bytes(), "audio/wav")},
            data={
                "model": config.WHISPER_MODEL,
                "language": "en",
                "response_format": "json",
                # Biases recognition toward the place names.
                "prompt": whisper_prompt(places),
            },
        )
        response.raise_for_status()
        return response.json()["text"].strip()

    def plan(self, transcript: str, places, here: str, busy: str) -> list:
        response = self._http.post(
            "/chat/completions",
            json={
                "model": config.LLM_MODEL,
                "temperature": 0,
                "reasoning_effort": "low",
                "messages": [
                    {"role": "system", "content": system_prompt(places, here, busy)},
                    {"role": "user", "content": transcript},
                ],
                "tools": [PLAN_TOOL],
                "tool_choice": {"type": "function", "function": {"name": "submit_plan"}},
            },
        )
        response.raise_for_status()
        calls = response.json()["choices"][0]["message"].get("tool_calls") or []
        if not calls or calls[0]["function"]["name"] != "submit_plan":
            raise PlanError("the language model did not submit a plan")
        try:
            return json.loads(calls[0]["function"]["arguments"])["actions"]
        except (json.JSONDecodeError, KeyError, TypeError) as err:
            raise PlanError("the language model's plan was malformed") from err


# --- Pipeline -------------------------------------------------------------------------


@dataclasses.dataclass
class Result:
    transcript: str
    actions: list[Action]
    error: str = ""
    source: str = ""  # "llm" or "keywords"
    note: str = ""  # Why the fallback was used, if it was.


def _describe_failure(err: Exception) -> str:
    if isinstance(err, concurrent.futures.TimeoutError):
        return "timed out"
    status = getattr(getattr(err, "response", None), "status_code", None)
    if status is not None:
        return f"HTTP {status}"
    return type(err).__name__


class Interpreter:
    """Turns speech or text into a Result on a worker thread."""

    def __init__(self, places, client: GroqClient | None = None,
                 timeout: float = config.NETWORK_TIMEOUT):
        self.places = list(places)
        self.client = client
        self.timeout = timeout
        self.state = ""  # "", "transcribing" or "thinking": for the HUD.
        self._jobs: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        # Calls run here so a hung connection can be abandoned at the deadline.
        self._calls = concurrent.futures.ThreadPoolExecutor(4, "groq")
        if client is not None:
            self._calls.submit(client.warm_up)
        threading.Thread(target=self._work, daemon=True).start()

    @property
    def online(self) -> bool:
        return self.client is not None

    def submit_audio(self, wav_path: Path, here: str, busy: str) -> None:
        self._jobs.put(("audio", wav_path, here, busy))

    def submit_text(self, text: str, here: str, busy: str) -> None:
        self._jobs.put(("text", text, here, busy))

    def poll(self) -> list[Result]:
        results = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                return results

    def _call(self, fn, *args):
        return self._calls.submit(fn, *args).result(timeout=self.timeout)

    def _work(self) -> None:
        while True:
            kind, payload, here, busy = self._jobs.get()
            try:
                if kind == "audio":
                    result = self.from_audio(payload, here, busy)
                else:
                    result = self.interpret(payload, here, busy)
            except Exception as err:  # Never let the worker die mid-demo.
                result = Result("", [], f"language layer error: {err}")
            self.state = ""
            self._results.put(result)

    def from_audio(self, wav_path: Path, here: str, busy: str) -> Result:
        if self.client is None:
            return Result("", [], "voice needs GROQ_API_KEY (offline): type the command instead")
        self.state = "transcribing"
        try:
            transcript = self._call(self.client.transcribe, wav_path, self.places)
        except Exception as err:
            return Result("", [], f"speech recognition failed ({_describe_failure(err)}): "
                                  "type the command instead")
        finally:
            wav_path.unlink(missing_ok=True)
        if not transcript or is_prompt_echo(transcript, self.places):
            return Result(transcript, [], "heard nothing clear: try again, closer to the mic")
        return self.interpret(transcript, here, busy)

    def interpret(self, text: str, here: str, busy: str) -> Result:
        """Synchronous: LLM when online, keyword matching otherwise or on failure."""
        note = "" if self.client is not None else "offline: no GROQ_API_KEY"
        if self.client is not None:
            self.state = "thinking"
            try:
                raw = self._call(self.client.plan, text, self.places, here, busy)
                return Result(text, validate(raw, self.places), source="llm")
            except PlanError as err:
                return Result(text, [], str(err), source="llm")
            except Exception as err:
                note = f"LLM {_describe_failure(err)}: keyword fallback"
        try:
            return Result(text, keyword_plan(text, self.places, here), source="keywords", note=note)
        except PlanError as err:
            return Result(text, [], str(err), source="keywords", note=note)
