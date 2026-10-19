"""Phase 5: validation, offline fallback, LLM client (mocked network) and task queue."""

import json
import time
import wave

import httpx
import mujoco
import numpy as np
import pytest

from robotic_dog_assets import navigation, scene
from robotic_dog_assets.language import (
    MAX_WAIT,
    Action,
    GroqClient,
    Interpreter,
    PlanError,
    keyword_plan,
    validate,
)
from robotic_dog_assets.tasks import TaskQueue
from robotic_dog_assets.textinput import parse
from test_navigation import _rig, _run

PLACES = list(navigation.load_places())


# --- Validation: the LLM is not trusted -----------------------------------------------


def test_validate_accepts_the_four_actions():
    actions = validate([
        {"action": "goto", "location": "Living Room"},
        {"action": "wait", "seconds": 2},
        {"action": "say", "text": "hello"},
        {"action": "stop"},
    ], PLACES)
    assert actions == [Action("goto", place="living_room"), Action("wait", seconds=2.0),
                       Action("say", text="hello"), Action("stop")]


@pytest.mark.parametrize("raw, why", [
    ([{"action": "goto", "location": "bedroom"}], "don't know a place called 'bedroom'"),
    ([{"action": "goto", "location": "kitchen"}, {"action": "goto", "location": "garage"}],
     "garage"),
    ([{"action": "move", "vx": 1.0}], "not allowed"),
    ([{"action": "goto", "location": [3.0, 1.0]}], "don't know a place"),
    ([{"action": "wait", "seconds": MAX_WAIT + 1}], "between"),
    ([{"action": "wait", "seconds": -1}], "between"),
    ([{"action": "wait", "seconds": "forever"}], "number"),
    ([], "no actions"),
    ([{"action": "stop"}] * 9, "too long"),
    ("goto kitchen", "no actions"),
])
def test_validate_rejects(raw, why):
    with pytest.raises(PlanError, match=why):
        validate(raw, PLACES)


def test_keyword_fallback():
    assert keyword_plan("go to the kitchen", PLACES, "home") == [Action("goto", place="kitchen")]
    assert keyword_plan("Go to the kitchen, then come back!", PLACES, "home") == [
        Action("goto", place="kitchen"), Action("goto", place="home")]
    assert keyword_plan("walk over to the living room", PLACES, "home") == [
        Action("goto", place="living_room")]
    assert keyword_plan("stop", PLACES, "home") == [Action("stop")]
    with pytest.raises(PlanError, match="no known place"):
        keyword_plan("go to the bedroom", PLACES, "home")


def test_typed_lines_go_to_the_language_layer():
    assert parse("Go to the kitchen, then come back") == (
        "instruction", "Go to the kitchen, then come back")
    assert parse("stop") == ("stop", "")


# --- Interpreter with a mocked Groq API ----------------------------------------------


def _client(handler):
    return GroqClient("test-key", transport=httpx.MockTransport(handler))


def _tool_reply(actions):
    return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{
        "type": "function",
        "function": {"name": "submit_plan", "arguments": json.dumps({"actions": actions})},
    }]}}]})


def test_llm_plan_is_validated_and_request_is_structured():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer test-key"
        return _tool_reply([{"action": "goto", "location": "kitchen"},
                            {"action": "goto", "location": "home"}])

    result = Interpreter(PLACES, _client(handler)).interpret(
        "go to the kitchen then come back", "home", "")
    assert result.source == "llm" and not result.error
    assert result.actions == [Action("goto", place="kitchen"), Action("goto", place="home")]
    assert seen["tool_choice"]["function"]["name"] == "submit_plan"
    assert "kitchen" in seen["messages"][0]["content"]
    assert "near: home" in seen["messages"][0]["content"]


def test_llm_unknown_place_is_rejected_not_substituted():
    client = _client(lambda r: _tool_reply([{"action": "goto", "location": "bedroom"}]))
    result = Interpreter(PLACES, client).interpret("go to the bedroom", "home", "")
    assert result.actions == [] and "bedroom" in result.error


def test_llm_free_text_reply_is_rejected():
    client = _client(lambda r: httpx.Response(200, json={"choices": [{"message": {
        "content": "Sure! Walking to the kitchen now."}}]}))
    result = Interpreter(PLACES, client).interpret("go to the kitchen", "home", "")
    assert result.actions == [] and "did not submit a plan" in result.error


@pytest.mark.parametrize("failure", ["network", "http500", "timeout"])
def test_network_failure_falls_back_to_keywords(failure):
    def handler(request):
        if failure == "network":
            raise httpx.ConnectError("no route to host")
        if failure == "timeout":
            time.sleep(1.0)
        return httpx.Response(500)

    started = time.monotonic()
    interpreter = Interpreter(PLACES, _client(handler), timeout=0.3)
    result = interpreter.interpret("go to the kitchen", "home", "")
    assert time.monotonic() - started < 0.9  # Hard deadline, not the request's own.
    assert result.source == "keywords" and "fallback" in result.note
    assert result.actions == [Action("goto", place="kitchen")]


def test_offline_without_key():
    interpreter = Interpreter(PLACES, None)
    result = interpreter.interpret("kitchen please", "home", "")
    assert result.actions == [Action("goto", place="kitchen")]
    assert "GROQ_API_KEY" in result.note
    assert "GROQ_API_KEY" in interpreter.from_audio(None, "home", "").error


def _silence(path):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\0" * 32000)
    return path


def test_speech_pipeline_on_worker_thread(tmp_path):
    def handler(request):
        if request.url.path.endswith("/audio/transcriptions"):
            assert b"whisper" in request.content
            return httpx.Response(200, json={"text": " Go to the kitchen. "})
        return _tool_reply([{"action": "goto", "location": "kitchen"}])

    interpreter = Interpreter(PLACES, _client(handler))
    wav = _silence(tmp_path / "talk.wav")
    interpreter.submit_audio(wav, "home", "")
    for _ in range(100):
        results = interpreter.poll()
        if results:
            break
        time.sleep(0.02)
    assert results[0].transcript == "Go to the kitchen."
    assert results[0].actions == [Action("goto", place="kitchen")]
    assert not wav.exists()  # Recordings are not kept.


def test_speech_failure_says_so(tmp_path):
    client = _client(lambda r: httpx.Response(503))
    result = Interpreter(PLACES, client).from_audio(_silence(tmp_path / "t.wav"), "home", "")
    assert "speech recognition failed (HTTP 503)" in result.error and not result.actions


# --- Task queue ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def apt_model():
    return scene.build_apartment()


def test_queue_runs_say_and_wait_and_stop(apt_model):
    d = mujoco.MjData(apt_model)
    navigator = navigation.Navigator(apt_model)
    tasks = TaskQueue(navigator)
    tasks.load([Action("say", text="hi"), Action("wait", seconds=1.0)])
    assert tasks.update(d) == "waiting 1 s" and tasks.said == "hi"
    assert tasks.describe() == 'say "hi" > [wait 1s]'
    d.time = 1.01
    tasks.update(d)
    assert not tasks.busy
    tasks.load([Action("goto", place="kitchen"), Action("goto", place="home")])
    tasks.update(d)
    assert navigator.active
    tasks.load([Action("stop")])
    tasks.update(d)
    assert not navigator.active and not tasks.busy


def test_two_part_instruction_runs_both_legs(policy):
    """'go to the kitchen, then come back': both legs, one after the other."""
    rig = _rig(policy, "home")
    m, d = rig[0], rig[1]
    navigator = navigation.Navigator(m)
    tasks = TaskQueue(navigator)
    tasks.load(keyword_plan("go to the kitchen, then come back", PLACES, "home"))
    reached = []
    _, _, controller, sensor, assist = rig
    for _ in range(int(60 / 0.02)):
        tasks.update(d)
        if not tasks.busy:
            break
        distances = sensor.read()
        auto = navigator.update(d, sensor.hit_points(navigation.SENSED_RANGE))
        if navigator.status.state == "arrived":
            reached.append(navigator.status.goal)
        command = assist.adjust(auto if auto is not None else np.zeros(3), distances)
        controller.apply(controller.compute_ctrl(command))
        assert not controller.is_down()
    assert reached == ["kitchen", "home"]
    assert np.linalg.norm(d.qpos[:2] - navigation.load_places()["home"]) <= navigation.ARRIVE_RADIUS


def test_abort_clears_the_queue_mid_journey(policy):
    rig = _rig(policy, "home")
    navigator = navigation.Navigator(rig[0])
    tasks = TaskQueue(navigator)
    tasks.load([Action("goto", place="kitchen"), Action("goto", place="sofa")])
    tasks.update(rig[1])
    _run(rig, navigator, 2.0)
    assert navigator.active
    tasks.clear()
    navigator.cancel("aborted")
    assert not tasks.busy and not navigator.active and tasks.update(rig[1]) == ""


def test_cancelled_goto_drops_the_rest(apt_model):
    d = mujoco.MjData(apt_model)
    navigator = navigation.Navigator(apt_model)
    tasks = TaskQueue(navigator)
    tasks.load([Action("goto", place="kitchen"), Action("goto", place="sofa")])
    tasks.update(d)
    navigator.cancel("manual override")
    assert "plan stopped: manual override" == tasks.update(d)
    assert not tasks.busy


@pytest.fixture(scope="module")
def policy():
    from robotic_dog_assets.policy import Policy

    return Policy()


def test_prompt_echo_is_not_an_instruction():
    from robotic_dog_assets.language import is_prompt_echo

    assert is_prompt_echo("Robot dog.", PLACES)
    assert is_prompt_echo("Places and", PLACES)
    assert is_prompt_echo("home, living room, sofa, shelf", PLACES)
    assert not is_prompt_echo("kitchen", PLACES)
    assert not is_prompt_echo("go to the kitchen", PLACES)
    assert not is_prompt_echo("sofa then home", PLACES)


def test_say_only_plan_does_not_cancel_a_trip(apt_model):
    d = mujoco.MjData(apt_model)
    navigator = navigation.Navigator(apt_model)
    tasks = TaskQueue(navigator)
    tasks.load([Action("goto", place="kitchen")])
    tasks.update(d)
    tasks.load([Action("say", text="Hello!")])
    assert navigator.active and tasks.busy and tasks.said == "Hello!"


def test_microphone_level_checks(tmp_path):
    from robotic_dog_assets.voice import level_problem

    def wav(samples):
        path = tmp_path / "t.wav"
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(np.asarray(samples, np.int16).tobytes())
        return path

    assert "clipping" in level_problem(wav(np.full(16000, -32768)))  # This laptop at +50 dB.
    assert "silent" in level_problem(wav(np.zeros(16000)))
    speech = 3000 * np.sin(np.linspace(0, 2000, 16000))
    assert level_problem(wav(speech)) is None


def test_connection_is_warmed_up_at_start():
    seen = []
    client = _client(lambda r: seen.append(r.url.path) or httpx.Response(200, json={"data": []}))
    Interpreter(PLACES, client)
    for _ in range(50):
        if seen:
            break
        time.sleep(0.02)
    assert seen == ["/openai/v1/models"]
