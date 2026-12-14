"""Gemeinsame Basisklasse aller Szenen."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

if TYPE_CHECKING:
    from projekte.game.app import App


class Scene:
    """Eine Szene reagiert auf Ereignisse, aktualisiert sich und zeichnet."""

    def __init__(self, app: App) -> None:
        self.app = app

    def on_enter(self) -> None:
        """Wird beim Betreten aufgerufen."""

    def on_exit(self) -> None:
        """Wird beim Verlassen aufgerufen."""

    def handle(self, event: pygame.event.Event) -> None:
        """Ein Ereignis verarbeiten."""

    def update(self, dt: float) -> None:
        """Logik um ``dt`` Sekunden weiterschalten."""

    def draw(self, screen: pygame.Surface) -> None:
        """Bild zeichnen."""
