"""Print the pad's pygame axis and button indices live, to fill in config.py.

  uv run python -m robotic_dog_assets.probe_gamepad

Move each stick along each direction and press each button; note which index
changes. Ctrl+C to quit.
"""

import os
import time

os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402


def main() -> None:
    pygame.joystick.init()
    pygame.display.init()
    print("waiting for a gamepad... (plug it in)")
    while pygame.joystick.get_count() == 0:
        pygame.event.pump()
        time.sleep(0.2)
    pad = pygame.joystick.Joystick(0)
    print(
        f"{pad.get_name()}: {pad.get_numaxes()} axes, {pad.get_numbuttons()} buttons, "
        f"{pad.get_numhats()} hats"
    )
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.JOYBUTTONDOWN:
                    print(f"\nbutton {event.button} pressed")
                elif event.type == pygame.JOYHATMOTION:
                    print(f"\nhat {event.hat} -> {event.value}")
            axes = "  ".join(
                f"a{i}:{pad.get_axis(i):+.2f}" for i in range(pad.get_numaxes())
            )
            print(f"\r{axes}   ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
