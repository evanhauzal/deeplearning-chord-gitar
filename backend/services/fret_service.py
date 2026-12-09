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
EXCLUDED_MODEL_LABELS = {"Bs_maj", "Es_maj"}
EXTRA_CHORD_SPECS = {
    "A_sus2": ("A_sus", "Asus2", "Asus2"),
    "B_sus2": ("B_sus", "Bsus2", "Bsus2"),
}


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


def resolve_model_target(label: str) -> str:
    if label in EXCLUDED_MODEL_LABELS:
        raise KeyError(label)
    if label in EXTRA_CHORD_SPECS:
        return EXTRA_CHORD_SPECS[label][0]
    if label in label_map():
        return label
    raise KeyError(label)


def _name(label):
    if label in EXTRA_CHORD_SPECS:
        _, display, shape_name = EXTRA_CHORD_SPECS[label]
        return display, shape_name
    root, quality = label.split("_")
    root = root.replace("s", "#")
    if quality == "sus":
        # Semua akar kres sus (C#, D#, F#, G#) memakai bentuk sus2.
        suffix = "sus2" if root in {"C#", "D#", "F#", "G#"} else "sus4"
    else:
        suffix = {"maj": "", "min": "m", "7": "7"}[quality]
    return root + {"maj": "", "min": "m", "7": "7", "sus": suffix}[quality], root + suffix


def chord(label: str) -> dict:
    labels = label_map()
    model_target = resolve_model_target(label)
    display, shape_name = _name(label)
    shape = _shapes().get(shape_name)
    if shape is None:
        raise ValueError(f"Bentuk akor belum tersedia: {label} ({shape_name})")
    root, raw_quality = label.split("_")
    quality = "sus" if raw_quality == "sus2" else raw_quality
    pitch = NAMES.index(shape_name[:2] if shape_name[:2] in NAMES else shape_name[:1])
    intervals = (0, 2, 7) if display.endswith("sus2") else INTERVALS[quality]
    notes = [NAMES[(pitch + step) % 12] for step in intervals]
    strings = []
    for index, position in enumerate(shape.strings):
        number = 6 - index
        fret = None if position is None else (position[0] if isinstance(position, tuple) else 0)
        note = None if fret is None else NAMES[(NAMES.index(OPEN[number][0]) + fret) % 12]
        strings.append({"string": number, "fret": fret, "finger": position[1] if isinstance(position, tuple) else None,
                        "state": "X" if fret is None else "O" if fret == 0 else "pressed", "note": note})
    return {"label": label, "model_target": model_target, "index": labels[model_target], "name": display,
            "category": "Sus" if quality == "sus" else "Minor" if quality == "min" else "7" if quality == "7" else "#" if root.endswith("s") else "Major",
            "quality": "sus2" if display.endswith("sus2") else "sus4" if quality == "sus" else quality,
            "notes": notes, "strings": strings,
            "barre": list(shape.barre) if shape.barre else None, "instructions": shape.instructions,
            "source_shape": shape_name}


def catalog() -> list[dict]:
    items = []
    for label, _ in sorted(label_map().items(), key=lambda item: item[1]):
        if label in EXCLUDED_MODEL_LABELS:
            continue
        items.append(chord(label))
        if label == "A_sus":
            items.append(chord("A_sus2"))
        elif label == "B_sus":
            items.append(chord("B_sus2"))
    return items
