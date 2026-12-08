"""Bridge label checkpoint ke bentuk jari sumber tanpa memindahkan dataset/sumber."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABEL_PATH = ROOT / "TRAINING_REPORTS_AUGMENTED_AUDIO" / "label_map_39.json"
SHAPES_PATH = ROOT / "PANDUAN CHORD" / "scripts" / "benchmark_overlay" / "chord_shapes.py"
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
OPEN = {6: ("E", 2), 5: ("A", 2), 4: ("D", 3), 3: ("G", 3), 2: ("B", 3), 1: ("E", 4)}
INTERVALS = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "sus": (0, 5, 7)}


def _shapes():
    name = "guitarvision_original_chord_shapes"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SHAPES_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].CHORDS


def label_map():
    labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    if len(labels) != 39 or set(labels.values()) != set(range(39)):
        raise ValueError("Peta kelas checkpoint tidak valid")
    return labels


def _name(label):
    root, quality = label.split("_")
    root = root.replace("s", "#")
    # B# dan E# adalah enharmonik C dan F; bentuk aslinya tidak disalin.
    shape_root = {"B#": "C", "E#": "F"}.get(root, root)
    if quality == "sus":
        # Pada katalog Cs/Ds/Gs hanya tersedia sus2; F# memakai sus4.
        suffix = "sus2" if root in {"C#", "D#", "G#"} else "sus4"
    else:
        suffix = {"maj": "", "min": "m", "7": "7"}[quality]
    return root + {"maj": "", "min": "m", "7": "7", "sus": suffix}[quality], shape_root + suffix


def chord(label: str) -> dict:
    labels = label_map()
    if label not in labels:
        raise KeyError(label)
    display, shape_name = _name(label)
    shape = _shapes().get(shape_name)
    if shape is None:
        raise ValueError(f"Bentuk akor belum tersedia: {label} ({shape_name})")
    root, quality = label.split("_")
    pitch = NAMES.index(shape_name[:2] if shape_name[:2] in NAMES else shape_name[:1])
    intervals = (0, 2, 7) if quality == "sus" and display.endswith("sus2") else INTERVALS[quality]
    notes = [NAMES[(pitch + step) % 12] for step in intervals]
    strings = []
    for index, position in enumerate(shape.strings):
        number = 6 - index
        fret = None if position is None else (position[0] if isinstance(position, tuple) else 0)
        note = None if fret is None else NAMES[(NAMES.index(OPEN[number][0]) + fret) % 12]
        strings.append({"string": number, "fret": fret, "finger": position[1] if isinstance(position, tuple) else None,
                        "state": "X" if fret is None else "O" if fret == 0 else "pressed", "note": note})
    return {"label": label, "index": labels[label], "name": display,
            "category": "Sus" if quality == "sus" else "Minor" if quality == "min" else "7" if quality == "7" else "#" if root.endswith("s") else "Major",
            "quality": "sus2" if display.endswith("sus2") else "sus4" if quality == "sus" else quality,
            "notes": notes, "strings": strings,
            "barre": list(shape.barre) if shape.barre else None, "instructions": shape.instructions,
            "source_shape": shape_name}


def catalog() -> list[dict]:
    return [chord(label) for label, _ in sorted(label_map().items(), key=lambda item: item[1])]
