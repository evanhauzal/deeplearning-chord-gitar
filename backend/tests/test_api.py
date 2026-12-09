import base64

import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.fret_service import catalog, label_map
from backend.services.multimodal_service import RollingAudioBuffer
from multimodal_dataset import AUDIO_SAMPLES, SAMPLE_RATE

client = TestClient(app)


def pcm(samples):
    return base64.b64encode((np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()).decode()


def test_catalog_exact_checkpoint_order_and_positions():
    chords = catalog()
    assert len(chords) == 39
    assert [chord['label'] for chord in chords] == list(label_map())
    assert all(len(chord['strings']) == 6 and chord['notes'] for chord in chords)
    assert all(s['state'] in ('X', 'O', 'pressed') and (s['finger'] in range(1, 5) if s['state'] == 'pressed' else s['finger'] is None)
               for chord in chords for s in chord['strings'])
    assert all(s['note'] in chord['notes'] for chord in chords for s in chord['strings'] if s['note'])
    assert client.get('/api/chords/Cs_sus').json()['source_shape'] == 'C#sus2'
    assert client.get('/api/chords/unknown').status_code == 404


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
    from PIL import Image
    import io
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
        ws.send_json({'type': 'target', 'target': 'not-a-chord'})
        assert ws.receive_json()['type'] == 'error'
        ws.send_json({'type': 'audio', 'audio': pcm(np.zeros(SAMPLE_RATE, dtype=np.float32)), 'sample_rate': SAMPLE_RATE})
        assert ws.receive_json()['type'] == 'level'
