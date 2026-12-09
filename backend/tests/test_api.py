import base64
import io

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.services.fret_service import EXCLUDED_MODEL_LABELS, catalog, label_map
from backend.services.multimodal_service import MultimodalService, RollingAudioBuffer
from multimodal_dataset import AUDIO_SAMPLES, SAMPLE_RATE

client = TestClient(app)


def pcm(samples):
    return base64.b64encode((np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()).decode()


def test_catalog_excludes_cres_b_e_and_uses_revised_sus2_positions():
    chords = catalog()
    labels = [chord['label'] for chord in chords]
    assert 'Bs_maj' not in labels and 'Es_maj' not in labels
    assert len(chords) == 39  # 37 label checkpoint + A_sus2 & B_sus2
    assert all(len(chord['strings']) == 6 and chord['notes'] for chord in chords)
    assert all(s['state'] in ('X', 'O', 'pressed') and (s['finger'] in range(1, 5) if s['state'] == 'pressed' else s['finger'] is None)
               for chord in chords for s in chord['strings'])
    assert all(s['note'] in chord['notes'] for chord in chords for s in chord['strings'] if s['note'])
    assert all(chord['model_target'] in label_map() for chord in chords)

    expected_sus2 = {
        'A_sus2': ('Asus2', 'A_sus', [(6, None, 'X'), (5, 0, 'O'), (4, 2, 'pressed'), (3, 2, 'pressed'), (2, 0, 'O'), (1, 0, 'O')]),
        'B_sus2': ('Bsus2', 'B_sus', [(6, None, 'X'), (5, 2, 'pressed'), (4, 4, 'pressed'), (3, 4, 'pressed'), (2, 2, 'pressed'), (1, 2, 'pressed')]),
        'Cs_sus': ('C#sus2', 'Cs_sus', [(6, None, 'X'), (5, 4, 'pressed'), (4, 6, 'pressed'), (3, 6, 'pressed'), (2, 4, 'pressed'), (1, 4, 'pressed')]),
        'Ds_sus': ('D#sus2', 'Ds_sus', [(6, None, 'X'), (5, 6, 'pressed'), (4, 8, 'pressed'), (3, 8, 'pressed'), (2, 6, 'pressed'), (1, 6, 'pressed')]),
        'Fs_sus': ('F#sus2', 'Fs_sus', [(6, None, 'X'), (5, 9, 'pressed'), (4, 11, 'pressed'), (3, 11, 'pressed'), (2, 9, 'pressed'), (1, 9, 'pressed')]),
        'Gs_sus': ('G#sus2', 'Gs_sus', [(6, None, 'X'), (5, 11, 'pressed'), (4, 13, 'pressed'), (3, 13, 'pressed'), (2, 11, 'pressed'), (1, 11, 'pressed')]),
    }
    by_label = {chord['label']: chord for chord in chords}
    for key, (name, model_target, expected_strings) in expected_sus2.items():
        item = client.get(f'/api/chords/{key}').json()
        assert item['name'] == name
        assert item['source_shape'] == name
        assert item['model_target'] == model_target
        assert [(s['string'], s['fret'], s['state']) for s in item['strings']] == expected_strings
        assert key in by_label

    assert client.get('/api/chords/Bs_maj').status_code == 404
    assert client.get('/api/chords/Es_maj').status_code == 404
    assert client.get('/api/chords/unknown').status_code == 404


def test_multimodal_masks_excluded_labels_and_resolves_sus2_target():
    svc = MultimodalService()
    idx_bs = svc.labels.index('Bs_maj')
    idx_es = svc.labels.index('Es_maj')
    idx_asus = svc.labels.index('A_sus')

    class FakeModel:
        def __call__(self, mel, _chroma, _img):
            logits = torch.full((mel.shape[0], 39), -10.0)
            logits[:, idx_bs] = 20.0
            logits[:, idx_es] = 18.0
            logits[:, idx_asus] = 5.0
            return logits

    svc._model = FakeModel()
    t = np.arange(AUDIO_SAMPLES) / SAMPLE_RATE
    strum = (0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    img = Image.new('RGB', (224, 224), 'gray')
    res = svc.predict(strum, img, target='A_sus2', require_strum=False, require_visual=False)
    assert res['predicted_chord'] == 'A_sus'
    assert res['is_match'] is True
    assert all(p['chord'] not in EXCLUDED_MODEL_LABELS for p in res['top3_predictions'])

    try:
        svc.predict(strum, img, target='Bs_maj', require_strum=False, require_visual=False)
        raise AssertionError('Bs_maj target harus ditolak')
    except ValueError:
        pass


def test_strings_and_tuner_endpoint():
    assert [s['string'] for s in client.get('/api/strings').json()] == ['E2', 'A2', 'D3', 'G3', 'B3', 'E4']
    sr = 16000
    t = np.arange(sr * 2) / sr
    audio = (0.35 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
    result = client.post('/api/tuner/analyze', json={'audio': pcm(audio), 'sample_rate': sr, 'string': 'A2'}).json()
    assert result['status'] == 'In-Tune / Pas'
    assert abs(result['cents']) <= 5
    assert client.post('/api/tuner/analyze', json={'audio': pcm(audio), 'sample_rate': sr, 'string': 'invalid'}).status_code == 422


def test_tuner_frequency_is_independent_from_selected_string():
    sr = 16000
    time = np.arange(round(1.5 * sr)) / sr
    audio = 0.7 * np.sin(2 * np.pi * 82.41 * time)
    frequencies = []
    for string in ('E2', 'E4'):
        result = client.post('/api/tuner/analyze', json={
            'audio': pcm(audio), 'sample_rate': sr, 'string': string}).json()
        frequencies.append(result['frequency_hz'])
    assert abs(frequencies[0] - frequencies[1]) < 0.1
    assert abs(frequencies[0] - 82.41) < 1.0


def test_inference_endpoints_validation_and_silence():
    image = io.BytesIO()
    Image.new('RGB', (120, 100), 'black').save(image, format='JPEG')
    body = {'audio': pcm(np.zeros(AUDIO_SAMPLES, dtype=np.float32)), 'sample_rate': SAMPLE_RATE,
            'image': base64.b64encode(image.getvalue()).decode(), 'target': 'A_maj'}
    assert client.post('/api/infer', json=body).json()['predicted_chord'] is None
    body['audio'] = 'not base64'
    assert client.post('/api/infer', json=body).status_code == 422


def test_websockets_and_rolling_buffer():
    buffer = RollingAudioBuffer()
    buffer.append(np.ones(AUDIO_SAMPLES, dtype=np.float32), SAMPLE_RATE)
    assert buffer.recent().shape == (AUDIO_SAMPLES,)
    with client.websocket_connect('/ws/tuner') as ws:
        ws.send_json({'type': 'audio', 'audio': pcm(np.zeros(SAMPLE_RATE, dtype=np.float32)),
                      'sample_rate': SAMPLE_RATE, 'string': 'E2'})
        assert ws.receive_json()['detected'] is False
    with client.websocket_connect('/ws/recognize') as ws:
        ws.send_json({'type': 'target', 'target': 'Bs_maj'})
        assert ws.receive_json()['type'] == 'error'
        ws.send_json({'type': 'target', 'target': 'A_sus2'})
        ws.send_json({'type': 'audio', 'audio': pcm(np.zeros(SAMPLE_RATE, dtype=np.float32)), 'sample_rate': SAMPLE_RATE})
        assert ws.receive_json()['type'] == 'level'
