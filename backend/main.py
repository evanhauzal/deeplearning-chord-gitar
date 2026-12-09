"""REST + WebSocket untuk alur stem, panduan fret, deteksi akor."""
import asyncio
import base64
from contextlib import suppress

import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.services import fret_service, stem_service
from backend.services.guide_service import GuideSession, _SharedPoseDetector, load_v2_bundle
from backend.services.multimodal_service import (MultimodalService, RollingAudioBuffer,
                                                  decode_audio, decode_image)
from multimodal_dataset import AUDIO_SAMPLES, SAMPLE_RATE
from realtime_demo import detect_strum_onset

app = FastAPI(title="GuitarVision Studio", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])
_service = None


def service():
    global _service
    if _service is None:
        _service = MultimodalService()
    return _service


class AudioRequest(BaseModel):
    audio: str
    sample_rate: int = Field(ge=8000, le=96000)
    string: str = "E2"
    tolerance: float = Field(default=5, ge=0, le=50)


class InferRequest(BaseModel):
    audio: str
    sample_rate: int = Field(default=SAMPLE_RATE, ge=8000, le=96000)
    image: str
    target: str | None = None


@app.get("/api/health")
def health():
    pt_path, cfg, imgsz = load_v2_bundle()
    return {"status": "ok", "checkpoint_available": service().checkpoint.is_file(),
            "model_loaded": service()._model is not None,
            "overlay_v2_available": pt_path.is_file(),
            "overlay_v2_config": cfg.name,
            "overlay_v2_imgsz": imgsz,
            "overlay_detector_loaded": _SharedPoseDetector._detector is not None}


@app.get("/api/strings")
def strings():
    return [{"string": name, "number": 6 - i, "frequency_hz": stem_service.STRINGS[name]}
            for i, name in enumerate(stem_service.STRING_ORDER)]


@app.post("/api/tuner/analyze")
def tuner_analyze(request: AudioRequest):
    try:
        return stem_service.analyze(decode_audio(request.audio, request.sample_rate, 6),
                                    request.string, request.sample_rate, request.tolerance)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/chords")
def chords():
    return fret_service.catalog()


@app.get("/api/chords/{label}")
def chord(label: str):
    try:
        return fret_service.chord(label)
    except KeyError as exc:
        raise HTTPException(404, "Akor tidak dikenal") from exc


@app.post("/api/infer")
async def infer(request: InferRequest):
    try:
        audio = decode_audio(request.audio, request.sample_rate)
        if request.sample_rate != SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=request.sample_rate, target_sr=SAMPLE_RATE)
        if len(audio) != AUDIO_SAMPLES:
            raise ValueError("Audio harus tepat 1 detik")
        return await asyncio.to_thread(service().predict, audio, decode_image(request.image), request.target)
    except (ValueError, OSError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.websocket("/ws/tuner")
async def tuner_socket(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            message = await ws.receive_json()
            if message.get("type") != "audio":
                continue
            try:
                rate = int(message.get("sample_rate", 16000))
                audio = decode_audio(message["audio"], rate, 6)
                result = await asyncio.to_thread(stem_service.analyze, audio, message["string"], rate)
                await ws.send_json(result)
            except (ValueError, KeyError) as exc:
                await ws.send_json({"error": str(exc)})
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/fret-guide")
async def fret_guide_socket(ws: WebSocket):
    await ws.accept()
    guide = GuideSession()
    try:
        while True:
            message = await ws.receive_json()
            if message.get("type") != "frame":
                continue
            try:
                result = await asyncio.to_thread(guide.process, decode_image(message["image"]),
                                                 message["chord"], message.get("corners"),
                                                 message.get("mode", "auto"),
                                                 message.get("hide_on_touch"))
                await ws.send_json(result)
            except (ValueError, KeyError, cv2.error) as exc:
                await ws.send_json({"type": "guide", "registered": False, "points": [],
                                    "status": f"Kalibrasi gagal: {exc}"})
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/recognize")
async def recognize_socket(ws: WebSocket):
    await ws.accept()
    buffer = RollingAudioBuffer()
    image = None
    target = None
    pending = None
    last_onset = -AUDIO_SAMPLES
    processing = None
    try:
        while True:
            message = await ws.receive_json()
            try:
                kind = message.get("type")
                if kind == "target":
                    target = message.get("target")
                    try:
                        fret_service.resolve_model_target(target)
                    except KeyError as exc:
                        raise ValueError("Target tidak dikenal") from exc
                elif kind == "frame":
                    image = decode_image(message["image"])
                elif kind == "audio":
                    rate = int(message.get("sample_rate", SAMPLE_RATE))
                    buffer.append(decode_audio(message["audio"], rate), rate)
                    recent = buffer.recent()
                    if recent is None:
                        continue
                    rms = float(np.sqrt(np.mean(recent.astype(np.float64) ** 2)))
                    await ws.send_json({"type": "level", "rms": rms})
                    if rms < 0.012 or image is None or target is None:
                        continue
                    if pending is None and buffer.total - last_onset >= AUDIO_SAMPLES:
                        onset = detect_strum_onset(recent, 0.012, 0.4)
                        if onset is not None:
                            last_onset = buffer.total - AUDIO_SAMPLES + onset
                            pending = max(0, last_onset - round(0.03 * SAMPLE_RATE))
                            await ws.send_json({"type": "status", "status": "Merekam 1 detik petikan..."})
                    if pending is not None and buffer.total >= pending + AUDIO_SAMPLES:
                        # Buffer berakhir pada sampel terbaru; cuplikan dari onset yang tertunda.
                        offset = buffer.total - (pending + AUDIO_SAMPLES)
                        clip = buffer.data[-(AUDIO_SAMPLES + offset):len(buffer.data) - offset if offset else None].copy()
                        pending = None
                        if len(clip) == AUDIO_SAMPLES and (processing is None or processing.done()):
                            async def run(samples, frame, selected):
                                try:
                                    result = await asyncio.to_thread(service().predict, samples, frame, selected)
                                    await ws.send_json({"type": "prediction", **result})
                                except (ValueError, RuntimeError, FileNotFoundError) as exc:
                                    await ws.send_json({"type": "error", "error": str(exc)})
                            processing = asyncio.create_task(run(clip, image.copy(), target))
            except (ValueError, KeyError) as exc:
                await ws.send_json({"type": "error", "error": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        if processing is not None:
            processing.cancel()
            with suppress(asyncio.CancelledError):
                await processing


@app.websocket("/ws/practice")
async def practice_socket(ws: WebSocket):
    """WebSocket terpadu: OverlayV2 (panduan fret) + MultimodalService (deteksi akor)."""
    await ws.accept()
    guide = GuideSession(hide_on_touch=False)
    buffer = RollingAudioBuffer()
    image = None
    target = "A_maj"
    mode = "auto"
    hide_on_touch = False
    pending = None
    last_onset = -AUDIO_SAMPLES
    processing_audio = None
    processing_guide = None
    send_lock = asyncio.Lock()

    async def send_safe(payload: dict):
        async with send_lock:
            await ws.send_json(payload)

    try:
        while True:
            message = await ws.receive_json()
            try:
                kind = message.get("type")
                if kind == "target":
                    candidate = message.get("target")
                    try:
                        fret_service.resolve_model_target(candidate)
                    except KeyError as exc:
                        raise ValueError("Target tidak dikenal") from exc
                    target = candidate
                    if "mode" in message:
                        mode = message["mode"]
                    if "hide_on_touch" in message:
                        hide_on_touch = bool(message["hide_on_touch"])
                elif kind == "config":
                    if "mode" in message:
                        mode = message["mode"]
                    if "hide_on_touch" in message:
                        hide_on_touch = bool(message["hide_on_touch"])
                    if message.get("reset"):
                        guide._reset_guard()
                elif kind == "frame":
                    decoded = decode_image(message["image"])
                    image = decoded
                    chord_label = message.get("chord") or target
                    corners = message.get("corners")
                    frame_mode = message.get("mode", mode)
                    frame_hide = bool(message.get("hide_on_touch", hide_on_touch))
                    if corners is not None and processing_guide is not None and not processing_guide.done():
                        await processing_guide
                    if processing_guide is None or processing_guide.done():
                        async def run_guide(frame_img, selected_chord, manual_corners, guide_mode, hide_flag):
                            try:
                                result = await asyncio.to_thread(
                                    guide.process, frame_img, selected_chord,
                                    manual_corners, guide_mode, hide_flag,
                                )
                                await send_safe(result)
                            except (ValueError, KeyError, cv2.error) as exc:
                                await send_safe({
                                    "type": "guide", "chord": selected_chord, "registered": False,
                                    "points": [], "corners": [], "status": f"Kalibrasi gagal: {exc}",
                                })
                        processing_guide = asyncio.create_task(
                            run_guide(decoded.copy(), chord_label, corners, frame_mode, frame_hide)
                        )
                elif kind == "audio":
                    rate = int(message.get("sample_rate", SAMPLE_RATE))
                    buffer.append(decode_audio(message["audio"], rate), rate)
                    recent = buffer.recent()
                    if recent is None:
                        continue
                    rms = float(np.sqrt(np.mean(recent.astype(np.float64) ** 2)))
                    await send_safe({"type": "level", "rms": rms})
                    if rms < 0.012 or image is None or target is None:
                        continue
                    if pending is None and buffer.total - last_onset >= AUDIO_SAMPLES:
                        onset = detect_strum_onset(recent, 0.012, 0.4)
                        if onset is not None:
                            last_onset = buffer.total - AUDIO_SAMPLES + onset
                            pending = max(0, last_onset - round(0.03 * SAMPLE_RATE))
                            await send_safe({"type": "status", "status": "Merekam 1 detik petikan..."})
                    if pending is not None and buffer.total >= pending + AUDIO_SAMPLES:
                        offset = buffer.total - (pending + AUDIO_SAMPLES)
                        clip = buffer.data[-(AUDIO_SAMPLES + offset):len(buffer.data) - offset if offset else None].copy()
                        pending = None
                        if len(clip) == AUDIO_SAMPLES and (processing_audio is None or processing_audio.done()):
                            async def run_audio(samples, frame_img, selected):
                                try:
                                    result = await asyncio.to_thread(service().predict, samples, frame_img, selected)
                                    await send_safe({"type": "prediction", **result})
                                except (ValueError, RuntimeError, FileNotFoundError) as exc:
                                    await send_safe({"type": "error", "error": str(exc)})
                            processing_audio = asyncio.create_task(run_audio(clip, image.copy(), target))
            except (ValueError, KeyError) as exc:
                await send_safe({"type": "error", "error": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        for task in (processing_audio, processing_guide):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
