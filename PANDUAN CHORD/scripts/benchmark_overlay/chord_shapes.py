"""Guitar chord shapes in standard tuning, from string 6 to string 1."""

from dataclasses import dataclass
import json
from pathlib import Path


FINGERS = ("", "Telunjuk", "Tengah", "Manis", "Kelingking")
FINGER_COLORS = ("", "#43e8ff", "#ffd64b", "#ff86bc", "#c6a6ff")


@dataclass(frozen=True)
class ChordShape:
    name: str
    strings: tuple
    barre: tuple | None = None
    quality: str | None = None

    @property
    def label(self):
        if self.quality == "mayor":
            return f"{self.name} mayor"
        if self.quality == "minor":
            return f"{self.name[:-1]} minor" if self.name.endswith("m") else f"{self.name} minor"
        return self.name

    @property
    def fingering(self):
        return tuple((6 - i, *press) for i, press in enumerate(self.strings) if isinstance(press, tuple))

    @property
    def press_steps(self):
        covered = set()
        steps = []
        if self.barre:
            top, bottom = self.barre
            fret = self.strings[6 - top][0]
            steps.append((f"{top}-{bottom}", 1, f"Ratakan telunjuk di fret {fret}, dari senar {top} sampai {bottom}"))
            covered = {string for string, wire, finger in self.fingering if wire == fret and finger == 1}
        steps.extend((str(string), finger, f"Senar {string}, fret {fret} · {FINGERS[finger]}")
                     for string, fret, finger in self.fingering if string not in covered)
        return sorted(steps, key=lambda step: step[1])

    @property
    def instructions(self):
        open_strings = [str(6 - i) for i, press in enumerate(self.strings) if press == 0]
        muted = [str(6 - i) for i, press in enumerate(self.strings) if press is None]
        parts = []
        if open_strings:
            open_names = " dan ".join(filter(None, (", ".join(open_strings[:-1]), open_strings[-1])))
            parts.append(f"Bunyikan senar {open_names} tanpa ditekan.")
        if muted:
            msg = f"Jangan bunyikan senar {' dan '.join(muted)}."
            if all(int(s) == 6 - i for i, s in enumerate(muted)):
                msg += f" Mulai genjreng dari senar {int(muted[-1]) - 1}."
            parts.append(msg)
        else:
            parts.append("Genjreng keenam senar.")
        return " ".join(parts)


MajorChord = ChordShape

# None means skip the string, 0 means open, and (fret, finger) means press.
CHORDS = {
    # Major (12)
    "C": ChordShape("C", (None, (3, 3), (2, 2), 0, (1, 1), 0), quality="mayor"),
    "C#": ChordShape("C#", (None, (4, 1), (6, 2), (6, 3), (6, 4), (4, 1)), (5, 1), quality="mayor"),
    "D": ChordShape("D", (None, None, 0, (2, 1), (3, 3), (2, 2)), quality="mayor"),
    "D#": ChordShape("D#", (None, None, (1, 1), (3, 2), (4, 4), (3, 3)), quality="mayor"),
    "E": ChordShape("E", (0, (2, 2), (2, 3), (1, 1), 0, 0), quality="mayor"),
    "F": ChordShape("F", ((1, 1), (3, 3), (3, 4), (2, 2), (1, 1), (1, 1)), (6, 1), quality="mayor"),
    "F#": ChordShape("F#", ((2, 1), (4, 3), (4, 4), (3, 2), (2, 1), (2, 1)), (6, 1), quality="mayor"),
    "G": ChordShape("G", ((3, 2), (2, 1), 0, 0, 0, (3, 3)), quality="mayor"),
    "G#": ChordShape("G#", ((4, 1), (6, 3), (6, 4), (5, 2), (4, 1), (4, 1)), (6, 1), quality="mayor"),
    "A": ChordShape("A", (None, 0, (2, 1), (2, 2), (2, 3), 0), quality="mayor"),
    "A#": ChordShape("A#", (None, (1, 1), (3, 2), (3, 3), (3, 4), (1, 1)), (5, 1), quality="mayor"),
    "B": ChordShape("B", (None, (2, 1), (4, 2), (4, 3), (4, 4), (2, 1)), (5, 1), quality="mayor"),
    # Minor (7)
    "Am": ChordShape("Am", (None, 0, (2, 2), (2, 3), (1, 1), 0), quality="minor"),
    "Bm": ChordShape("Bm", (None, (2, 1), (4, 3), (4, 4), (3, 2), (2, 1)), (5, 1), quality="minor"),
    "Cm": ChordShape("Cm", (None, (3, 1), (5, 3), (5, 4), (4, 2), (3, 1)), (5, 1), quality="minor"),
    "Dm": ChordShape("Dm", (None, None, 0, (2, 2), (3, 3), (1, 1)), quality="minor"),
    "Em": ChordShape("Em", (0, (2, 2), (2, 3), 0, 0, 0), quality="minor"),
    "Fm": ChordShape("Fm", ((1, 1), (3, 3), (3, 4), (1, 1), (1, 1), (1, 1)), (6, 1), quality="minor"),
    "Gm": ChordShape("Gm", ((3, 1), (5, 3), (5, 4), (3, 1), (3, 1), (3, 1)), (6, 1), quality="minor"),
    # Dominant 7 (7)
    "A7": ChordShape("A7", (None, 0, (2, 2), 0, (2, 3), 0)),
    "B7": ChordShape("B7", (None, (2, 2), (1, 1), (2, 3), 0, (2, 4))),
    "C7": ChordShape("C7", (None, (3, 3), (2, 2), (3, 4), (1, 1), 0)),
    "D7": ChordShape("D7", (None, None, 0, (2, 2), (1, 1), (2, 3))),
    "E7": ChordShape("E7", (0, (2, 2), 0, (1, 1), 0, 0)),
    "F7": ChordShape("F7", ((1, 1), (3, 3), (1, 1), (2, 2), (1, 1), (1, 1)), (6, 1)),
    "G7": ChordShape("G7", ((3, 3), (2, 2), 0, 0, 0, (1, 1))),
    # Sus2 (7)
    "Asus2": ChordShape("Asus2", (None, 0, (2, 1), (2, 2), 0, 0)),
    "Bsus2": ChordShape("Bsus2", (None, (2, 1), (4, 3), (4, 4), (2, 1), (2, 1)), (5, 1)),
    "C#sus2": ChordShape("C#sus2", (None, (4, 1), (6, 3), (6, 4), (4, 1), (4, 1)), (5, 1)),
    "D#sus2": ChordShape("D#sus2", ((6, 1), (8, 3), (8, 4), (8, 2), (6, 1), (6, 1)), (6, 1)),
    "F#sus2": ChordShape("F#sus2", (None, None, (4, 4), (1, 1), (2, 2), (2, 3))),
    "Gsus2": ChordShape("Gsus2", ((3, 2), 0, 0, 0, (3, 3), (3, 4))),
    "G#sus2": ChordShape("G#sus2", (None, None, (6, 4), (3, 1), (4, 2), (4, 3))),
    # Sus4 (8)
    "Asus4": ChordShape("Asus4", (None, 0, (2, 1), (2, 2), (3, 3), 0)),
    "Bsus4": ChordShape("Bsus4", (None, (2, 1), (4, 2), (4, 3), (5, 4), (2, 1)), (5, 1)),
    "Csus4": ChordShape("Csus4", (None, (3, 3), (3, 4), 0, (1, 1), (1, 2))),
    "Dsus4": ChordShape("Dsus4", (None, None, 0, (2, 1), (3, 3), (3, 4))),
    "Esus4": ChordShape("Esus4", (0, (2, 2), (2, 3), (2, 4), 0, 0)),
    "Fsus4": ChordShape("Fsus4", ((1, 1), (3, 2), (3, 3), (3, 4), (1, 1), (1, 1)), (6, 1)),
    "F#sus4": ChordShape("F#sus4", ((2, 1), (4, 2), (4, 3), (4, 4), (2, 1), (2, 1)), (6, 1)),
    "Gsus4": ChordShape("Gsus4", ((3, 2), None, 0, 0, (1, 1), (3, 3))),
}

CHORD_ALIASES = {
    "b#": "C", "e#": "F",
    "db": "C#", "eb": "D#", "gb": "F#", "ab": "G#", "bb": "A#",
    "asus": "Asus4", "bsus": "Bsus4", "csus": "Csus4",
    "dsus": "Dsus4", "esus": "Esus4", "fsus": "Fsus4", "gsus": "Gsus4",
}
_CANONICAL = {key.lower(): key for key in CHORDS}


def resolve_chord(name: str) -> ChordShape:
    text = " ".join(name.strip().split())
    if text in CHORDS:
        return CHORDS[text]
    low = text.lower()
    for suffix in (" mayor", " major"):
        if low.endswith(suffix):
            low = low[:-len(suffix)].strip()
            break
    if low.endswith(" minor"):
        low = f"{low[:-6].strip()}m"
    if low in _CANONICAL:
        return CHORDS[_CANONICAL[low]]
    if low in CHORD_ALIASES:
        return CHORDS[CHORD_ALIASES[low]]
    raise KeyError(f"Chord tidak dikenal: {name}. Gunakan --list-chords untuk daftar label dataset.")


def dataset_chord_labels():
    path = Path(__file__).resolve().parents[2] / "datasets" / "data teman" / "chord_catalog.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    return tuple(entry["label"] for entry in catalog["catalog"] if entry["shape_status"] == "cataloged")


def print_dataset_chords():
    for label in dataset_chord_labels():
        shape = resolve_chord(label)
        print(label if label == shape.name else f"{label} -> {shape.name}")
