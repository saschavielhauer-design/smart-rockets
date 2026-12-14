"""Lädt Grafiken und Töne (erzeugt sie bei Bedarf selbst) und kapselt die Audio-Ausgabe."""

from __future__ import annotations

from pathlib import Path

import pygame

from projekte.game.assetgen import generate_all

ASSET_DIR = Path("assets")
SOUNDS = ("thrust", "crash", "land", "checkpoint", "capsule", "beep", "go")


class Assets:
    """Bilder, Sounds und Schrift."""

    def __init__(self, root: Path = ASSET_DIR) -> None:
        if not (root / "img" / "rocket.png").exists() or not (root / "snd" / "music.wav").exists():
            generate_all(root)
        img = root / "img"

        def load(n: str) -> pygame.Surface:
            return pygame.image.load(str(img / f"{n}.png")).convert_alpha()

        raw = load("rocket")
        self.rocket = pygame.transform.smoothscale(raw, (18, 31))
        self.ghost = self.rocket.copy()
        self.ghost.fill((40, 120, 255, 0), special_flags=pygame.BLEND_RGBA_ADD)
        self.ghost.set_alpha(150)
        self.flames = [pygame.transform.smoothscale(load(f"flame{i}"), (11, 24)) for i in range(3)]
        self.capsule = load("capsule")
        self.rock = load("rock")
        self.background = pygame.image.load(str(img / "background.png")).convert()
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.music: pygame.mixer.Sound | None = None
        self.muted = False
        self.audio = False
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1)
            self.audio = True
            for name in SOUNDS:
                self.sounds[name] = pygame.mixer.Sound(str(root / "snd" / f"{name}.wav"))
            self.sounds["thrust"].set_volume(0.25)
            self.music = pygame.mixer.Sound(str(root / "snd" / "music.wav"))
            self.music.set_volume(0.25)
        except (pygame.error, FileNotFoundError):
            self.audio = False
        self._music_ch: pygame.mixer.Channel | None = None
        self._thrust_ch: pygame.mixer.Channel | None = None

    def play(self, name: str) -> None:
        """Spielt einen Effekt einmal."""
        if self.audio and not self.muted and name in self.sounds:
            self.sounds[name].play()

    def thrust(self, on: bool) -> None:
        """Triebwerksgeräusch als Schleife ein-/ausschalten."""
        if not self.audio:
            return
        if on and not self.muted:
            if self._thrust_ch is None or not self._thrust_ch.get_busy():
                self._thrust_ch = self.sounds["thrust"].play(loops=-1)
        elif self._thrust_ch is not None:
            self._thrust_ch.stop()
            self._thrust_ch = None

    def start_music(self) -> None:
        """Hintergrundmusik starten (Schleife)."""
        if (
            self.audio
            and self.music is not None
            and not self.muted
            and (self._music_ch is None or not self._music_ch.get_busy())
        ):
            self._music_ch = self.music.play(loops=-1)

    def toggle_mute(self) -> None:
        """Ton an/aus."""
        self.muted = not self.muted
        if self.muted:
            self.thrust(False)
            if self._music_ch is not None:
                self._music_ch.stop()
        else:
            self.start_music()
