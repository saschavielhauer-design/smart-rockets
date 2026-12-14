# Assets und Lizenzen

Alle Bilder und Töne in `assets/` sind **selbst erzeugt** (Skript `tools/make_assets.py`, Code in
`src/projekte/game/assetgen.py`) und stehen unter **CC0 1.0** (Public Domain). Es sind keine Fremd-Assets
enthalten, daher gibt es keine Namensnennungspflicht.

| Datei | Inhalt | Herkunft |
|---|---|---|
| `img/rocket.png`, `img/flame0-2.png` | Rakete und Flammen-Animation | prozedural mit pygame gezeichnet |
| `img/capsule.png`, `img/rock.png` | Treibstoffkapsel, Felsen-Textur | prozedural |
| `img/background.png` | Sternenhimmel mit Verlauf | prozedural |
| `snd/*.wav` | Schub, Absturz, Landung, Checkpoint, Kapsel, Countdown | per Synthese (numpy) erzeugt |
| `snd/music.wav` | Hintergrundmusik-Schleife | per Synthese (numpy) erzeugt |

Neu erzeugen: `./run.sh` startet das Spiel und erzeugt fehlende Assets automatisch; zum Erzwingen
`python tools/make_assets.py` ausführen.

Schrift: Standardschrift von pygame-ce (freesansbold.ttf, GNU FreeFont, GPL mit Font-Ausnahme) – wird nur zur Laufzeit geladen, nicht mitgeliefert.
