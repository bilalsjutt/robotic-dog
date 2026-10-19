"""Runs a validated action list one step at a time on top of the Navigator.

goto hands a place to the Phase 4 navigator and waits until it arrives; a failed
or cancelled goto drops the rest of the plan. wait counts simulation time, so it
pauses with the demo. Abort, stop and manual override clear the whole queue.
"""

import mujoco

from robotic_dog_assets.language import Action
from robotic_dog_assets.navigation import Navigator


class TaskQueue:
    def __init__(self, navigator: Navigator):
        self.navigator = navigator
        self.actions: list[Action] = []
        self.index = 0
        self.said = ""
        self._running = False
        self._until = 0.0

    @property
    def busy(self) -> bool:
        return self.index < len(self.actions)

    @property
    def current(self) -> Action | None:
        return self.actions[self.index] if self.busy else None

    def load(self, actions: list[Action]) -> None:
        """Replace whatever was running with a new plan (started on the next update).

        A plan that only talks (say) is shown without stopping the current one:
        a greeting, or a misheard instruction answered with "sorry?", must not
        cancel a trip.
        """
        if actions and all(a.kind == "say" for a in actions):
            self.said = " ".join(a.text for a in actions)
            return
        self.navigator.cancel("new plan")
        self.actions, self.index, self._running = list(actions), 0, False
        self.said = ""

    def clear(self, reason: str = "plan cleared") -> str:
        if self.busy:
            self.actions, self.index, self._running = [], 0, False
            return reason
        return ""

    def update(self, mj_data: mujoco.MjData) -> str:
        """Advance the plan; returns a message when something happened, else ''."""
        message = ""
        while self.busy:
            action = self.current
            if not self._running:
                self._running = True
                message = self._start(action, mj_data)
                if not self.busy:  # stop, or a goto that failed straight away.
                    return message
                if not self._running:  # say: done at once.
                    continue
                return message
            done, failure = self._check(action, mj_data)
            if failure:
                self.actions, self.index, self._running = [], 0, False
                return failure
            if not done:
                return message
            message = (f"arrived at {action.place}" if action.kind == "goto"
                       else message)
            self.index, self._running = self.index + 1, False
        return message

    def _start(self, action: Action, mj_data) -> str:
        if action.kind == "goto":
            message = self.navigator.go_to(action.place, mj_data)
            if self.navigator.status.state == "failed" or not self.navigator.active:
                self.actions, self.index, self._running = [], 0, False
                return f"plan stopped: {message}"
            return message
        if action.kind == "wait":
            self._until = mj_data.time + action.seconds
            return f"waiting {action.seconds:g} s"
        if action.kind == "say":
            self.said = action.text
            self.index, self._running = self.index + 1, False
            return f'says: "{action.text}"'
        # stop
        self.actions, self.index, self._running = [], 0, False
        return self.navigator.cancel("stopped") or "stopped"

    def _check(self, action: Action, mj_data) -> tuple[bool, str]:
        """(finished, failure message)."""
        if action.kind == "goto":
            status = self.navigator.status
            if status.state == "arrived" and status.goal == action.place:
                return True, ""
            if status.state == "failed":
                return False, f"plan stopped: {status.message}"
            if not self.navigator.active:
                return False, f"plan stopped: {status.message or 'cancelled'}"
            return False, ""
        return mj_data.time >= self._until, ""

    def describe(self) -> str:
        """The plan for the HUD, the running step in brackets."""
        if not self.busy:
            return "-"
        steps = [f"[{a}]" if i == self.index else str(a)
                 for i, a in enumerate(self.actions)]
        return " > ".join(steps)
