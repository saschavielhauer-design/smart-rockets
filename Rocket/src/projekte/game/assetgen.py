"""Erzeugt alle Grafiken und Töne selbst (CC0): Sprites per pygame, Klänge per numpy-Synthese."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pygame

SR = 22050


# ----------------------------------------------------------------------------- Grafik
def _ss(w: int, h: int, scale: int = 4) -> pygame.Surface:
    return pygame.Surface((w * scale, h * scale), pygame.SRCALPHA)


def _finish(surf: pygame.Surface, w: int, h: int) -> pygame.Surface:
    return pygame.transform.smoothscale(surf, (w, h))


def make_rocket() -> pygame.Surface:
    """Rakete (Nase oben), 32×56."""
    k = 4
    s = _ss(32, 56, k)
    body = [(16, 2), (24, 16), (24, 44), (8, 44), (8, 16)]
    pygame.draw.polygon(s, (225, 228, 235), [(x * k, y * k) for x, y in body])
    pygame.draw.polygon(s, (205, 55, 50), [(x * k, y * k) for x, y in [(16, 2), (21.5, 11), (10.5, 11)]])
    pygame.draw.polygon(s, (190, 45, 45), [(x * k, y * k) for x, y in [(8, 36), (1, 52), (8, 46)]])
    pygame.draw.polygon(s, (190, 45, 45), [(x * k, y * k) for x, y in [(24, 36), (31, 52), (24, 46)]])
    pygame.draw.circle(s, (60, 120, 200), (16 * k, 24 * k), 5 * k)
    pygame.draw.circle(s, (170, 215, 255), (14.5 * k, 22.5 * k), 2 * k)
    pygame.draw.rect(s, (120, 125, 140), (9 * k, 44 * k, 14 * k, 5 * k), border_radius=k)
    pygame.draw.polygon(
        s, (150, 155, 170), [(x * k, y * k) for x, y in [(8, 44), (24, 44), (24, 16), (22, 16), (22, 44)]]
    )
    return _finish(s, 32, 56)


def make_flame(frame: int) -> pygame.Surface:
    """Flamme (3 Frames), 20×44."""
    k = 4
    s = _ss(20, 44, k)
    length = (26, 36, 30)[frame % 3]
    pygame.draw.polygon(s, (255, 120, 20), [(x * k, y * k) for x, y in [(2, 0), (18, 0), (10, length)]])
    pygame.draw.polygon(s, (255, 210, 60), [(x * k, y * k) for x, y in [(5, 0), (15, 0), (10, length * 0.62)]])
    pygame.draw.polygon(s, (255, 250, 200), [(x * k, y * k) for x, y in [(7.5, 0), (12.5, 0), (10, length * 0.3)]])
    return _finish(s, 20, 44)


def make_capsule() -> pygame.Surface:
    """Treibstoffkapsel, 28×28."""
    k = 4
    s = _ss(28, 28, k)
    pygame.draw.circle(s, (30, 130, 60), (14 * k, 14 * k), 13 * k)
    pygame.draw.circle(s, (80, 220, 110), (14 * k, 14 * k), 10 * k)
    pygame.draw.rect(s, (20, 90, 40), (11 * k, 8 * k, 6 * k, 12 * k), border_radius=k)
    pygame.draw.rect(s, (250, 250, 250), (12.5 * k, 10 * k, 3 * k, 8 * k))
    pygame.draw.circle(s, (210, 255, 220), (10 * k, 9 * k), 2 * k)
    return _finish(s, 28, 28)


def make_rock_tile(size: int = 128, seed: int = 4) -> pygame.Surface:
    """Nahtlose Felsstruktur aus mehrlagigem Rauschen."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size))
    for octave, amp in ((4, 1.0), (8, 0.6), (16, 0.35), (32, 0.2)):
        small = rng.random((octave, octave))
        reps = size // octave
        big = np.kron(small, np.ones((reps, reps)))
        acc += amp * big
    acc = (acc - acc.min()) / (np.ptp(acc) + 1e-9)
    rgb = np.stack([58 + 60 * acc, 50 + 50 * acc, 62 + 55 * acc], axis=2).astype(np.uint8)
    surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
    return surf.convert_alpha()


def make_background(w: int = 1000, h: int = 640, seed: int = 9) -> pygame.Surface:
    """Sternenhimmel mit Farbverlauf."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(0, 1, h)[:, None]
    top, bottom = np.array([8, 10, 34]), np.array([58, 34, 84])
    img = (top * (1 - ys) + bottom * ys)[:, None, :].repeat(w, axis=1)
    surf = pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8).swapaxes(0, 1))
    for _ in range(170):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        c = int(rng.integers(120, 255))
        r = int(rng.choice([1, 1, 1, 2]))
        pygame.draw.circle(surf, (c, c, min(255, c + 20)), (x, y), r)
    return surf.convert()


# ----------------------------------------------------------------------------- Ton
def _env(n: int, attack: float = 0.01, decay: float = 4.0) -> np.ndarray:
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-decay * t)


def _tri(freq: np.ndarray | float, n: int) -> np.ndarray:
    t = np.arange(n) / SR
    return 2.0 / np.pi * np.arcsin(np.sin(2 * np.pi * freq * t))


def _sq(freq: float, n: int, duty: float = 0.5) -> np.ndarray:
    t = np.arange(n) / SR
    return np.where((t * freq) % 1.0 < duty, 1.0, -1.0)


def _write_wav(path: Path, data: np.ndarray) -> None:
    pcm = (np.clip(data, -1, 1) * 32000).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def make_sounds(out: Path) -> None:
    """Schreibt alle Soundeffekte und die Hintergrundmusik als WAV."""
    rng = np.random.default_rng(1)
    n = SR // 2
    noise = rng.normal(size=n)
    lp = np.convolve(noise, np.ones(24) / 24, mode="same")  # dumpfes Rauschen = Triebwerk
    _write_wav(out / "thrust.wav", 0.5 * lp / np.abs(lp).max() * (0.8 + 0.2 * _tri(7.0, n)))
    n = int(SR * 0.9)
    boom = rng.normal(size=n) * _env(n, 0.002, 4.5)
    boom = np.convolve(boom, np.ones(6) / 6, mode="same") + 0.7 * np.sin(
        2 * np.pi * (90 - 60 * np.arange(n) / n) * np.arange(n) / SR
    ) * _env(n, 0.005, 5)
    _write_wav(out / "crash.wav", 0.9 * boom / np.abs(boom).max())
    notes = [523.25, 659.25, 783.99, 1046.5]
    land = np.zeros(int(SR * 0.9))
    for i, f in enumerate(notes):
        seg = _tri(f, int(SR * 0.5)) * _env(int(SR * 0.5), 0.005, 5)
        s0 = int(i * 0.12 * SR)
        land[s0 : s0 + len(seg)] += seg
    _write_wav(out / "land.wav", 0.6 * land / np.abs(land).max())
    n = 2 * int(SR * 0.11)
    cp = np.concatenate([_sq(660, n // 2) * 0.4, _sq(990, n // 2) * 0.4]) * _env(n, 0.003, 7)
    _write_wav(out / "checkpoint.wav", cp)
    n = int(SR * 0.25)
    coin = np.concatenate([_sq(988, n // 3, 0.25), _sq(1319, 2 * (n // 3), 0.25)]) * 0.35
    coin = coin[:n] * _env(len(coin[:n]), 0.002, 8)
    _write_wav(out / "capsule.wav", coin)
    n = int(SR * 0.15)
    _write_wav(out / "beep.wav", _tri(440.0, n) * _env(n, 0.005, 12) * 0.7)
    n = int(SR * 0.35)
    _write_wav(out / "go.wav", _tri(880.0, n) * _env(n, 0.005, 6) * 0.8)
    _write_wav(out / "music.wav", _music())


def _music() -> np.ndarray:
    """Ruhige Chiptune-Schleife: Am – F – C – G, Arpeggio + Bass + Pad (8 Takte, ~17 s)."""
    bpm, beats_per_bar = 110, 4
    beat = 60.0 / bpm
    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    bars = 8
    total = int(SR * beat * beats_per_bar * bars)
    out = np.zeros(total)
    step = int(SR * beat / 2)
    for bar in range(bars):
        ch = chords[bar % 4]
        for i in range(8):
            f = ch[[0, 1, 2, 1, 0, 1, 2, 1][i]] * (2 if i % 4 == 2 else 1)
            s0 = (bar * 8 + i) * step
            seg = _sq(f * 2, step, 0.25) * _env(step, 0.004, 6.0) * 0.16
            out[s0 : s0 + step] += seg
        b0 = bar * 4 * int(SR * beat)
        bass = _tri(ch[0] / 2, int(SR * beat * 4)) * 0.28
        out[b0 : b0 + len(bass)] += (
            bass * np.minimum(np.arange(len(bass)) / 2000, 1) * np.exp(-0.25 * np.arange(len(bass)) / SR)
        )
        pad = np.sum([_tri(f, int(SR * beat * 4)) for f in ch], axis=0) * 0.05
        out[b0 : b0 + len(pad)] += pad
    out /= np.abs(out).max() * 1.2
    fade = np.linspace(0, 1, 400)
    out[:400] *= fade
    out[-400:] *= fade[::-1]
    return out


def generate_all(root: Path) -> None:
    """Erzeugt fehlende Assets in ``root`` (``img/`` und ``snd/``)."""
    (root / "img").mkdir(parents=True, exist_ok=True)
    (root / "snd").mkdir(parents=True, exist_ok=True)
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN) if pygame.display.get_surface() is None else None
    images = {
        "rocket": make_rocket(),
        "flame0": make_flame(0),
        "flame1": make_flame(1),
        "flame2": make_flame(2),
        "capsule": make_capsule(),
        "rock": make_rock_tile(),
        "background": make_background(),
    }
    for name, surf in images.items():
        pygame.image.save(surf, str(root / "img" / f"{name}.png"))
    make_sounds(root / "snd")
