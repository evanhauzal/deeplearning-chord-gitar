const $ = id => document.getElementById(id);
function resolveBackendBase() {
  const clean = value => value.trim().replace(/\/+$/, '');
  const params = new URLSearchParams(location.search);
  if (params.has('backend')) {
    const url = clean(params.get('backend') || '');
    if (url) {
      localStorage.setItem('GUITARVISION_API_URL', url);
      return url;
    }
  }
  const saved = localStorage.getItem('GUITARVISION_API_URL');
  if (saved) {
    const url = clean(saved);
    // Quick Tunnel berubah setiap restart; pindahkan konfigurasi lama ke URL permanen.
    if (!url.endsWith('.trycloudflare.com')) return url;
    localStorage.removeItem('GUITARVISION_API_URL');
  }
  if (location.hostname === 'localhost' || location.hostname === '127.0.0.1')
    return `${location.protocol}//${location.hostname}:8000`;
  return 'https://crestless-trio-relish.ngrok-free.dev';
}
const API = resolveBackendBase();
const WS = API.replace(/^http/, 'ws');
let step = 1, strings = [], chords = [], selectedString = 'E2', selectedChord = 'A_maj';
let tuned = new Set(), filter = 'Semua', stream = null, context = null, source = null, processor = null, socket = null, tunerSamples = [], tunerBusy = false;

function error(message) {
  const box = $('alert');
  box.textContent = message;
  box.classList.remove('hidden');
  clearTimeout(box._timeout);
  box._timeout = setTimeout(() => box.classList.add('hidden'), 6500);
}

async function get(path) {
  const response = await fetch(API + path, {headers: {'ngrok-skip-browser-warning': 'true'}});
  if (!response.ok) throw new Error(`API ${response.status}: ${path}`);
  return response.json();
}

function view(number) {
  stopMedia();
  if (typeof stopPractice === 'function') stopPractice();
  step = number;
  document.querySelectorAll('.stage').forEach((section, index) => section.classList.toggle('hidden', index !== number - 1));
  document.querySelectorAll('.step').forEach((item, index) => {
    item.classList.toggle('active', index === number - 1);
    item.classList.toggle('done', index < number - 1);
  });
  $('hero-banner').classList.toggle('hidden', number === 2);
  document.querySelector('.shell').classList.toggle('practice-wide', number === 2);
  document.querySelector('.session-id').textContent = `0${number} / 02`;
  if (number === 2) {
    const chord = chords.find(c => c.label === selectedChord);
    $('target-name').textContent = chord?.name || selectedChord;
    setTargetStatus('standby', 'Aktifkan kamera & mikrofon, lalu petik akor target…');
  }
  window.scrollTo({top: 0, behavior: 'smooth'});
}

function setTargetStatus(state, badgeText, subnoteText) {
  const badge = $('match-badge');
  const pill = $('target-state-pill');
  const subnote = $('target-subnote');
  if (badge) {
    badge.className = `match-badge ${state}`;
    if (badgeText != null) badge.textContent = badgeText;
  }
  if (pill) {
    const map = {
      standby: ['pill neutral', 'STANDBY'],
      waiting: ['pill amber', 'MENDENGARKAN'],
      recording: ['pill amber', 'MEREKAM 1S'],
      correct: ['pill active', 'SESUAI TARGET'],
      wrong: ['pill neutral', 'KOREKSI'],
    };
    const [cls, label] = map[state] || map.standby;
    pill.className = cls;
    pill.textContent = label;
  }
  if (subnote) {
    if (subnoteText != null) {
      subnote.textContent = subnoteText;
    } else if (state === 'standby') {
      subnote.textContent = 'Pilih akor di katalog kiri, lalu aktifkan kamera & mikrofon untuk mulai.';
    } else if (state === 'waiting') {
      subnote.textContent = 'Posisikan jari mengikuti titik overlay, lalu genjreng atau petik akor target.';
    } else if (state === 'recording') {
      subnote.textContent = 'Menangkap audio dan frame video untuk inferensi MobileNetV3 + AudioCNN…';
    } else if (state === 'correct') {
      subnote.textContent = 'Bagus! Anda dapat beralih ke akor berikutnya di katalog kiri.';
    } else if (state === 'wrong') {
      subnote.textContent = 'Bandingkan posisi jari Anda dengan titik overlay atau diagram referensi kiri.';
    }
  }
}

function renderStrings() {
  $('string-list').replaceChildren(...strings.map(item => {
    const button = document.createElement('button');
    button.className = `string-row ${item.string === selectedString ? 'active' : ''} ${tuned.has(item.string) ? 'tuned' : ''}`;
    button.innerHTML = `<span class="number">${item.number.toString().padStart(2,'0')}</span><span class="name">${item.string}</span><span class="hz">${item.frequency_hz.toFixed(2)} Hz</span><span class="check">✓</span>`;
    button.onclick = () => {
      selectedString = item.string;
      tunerSamples = [];
      $('tuner-note').innerHTML = `${item.string.slice(0,-1)}<span>${item.string.slice(-1)}</span>`;
      $('tuner-target').textContent = `TARGET ${item.frequency_hz.toFixed(2)} Hz`;
      $('frequency').innerHTML = '— <span>Hz</span>';
      $('cents').innerHTML = '— <span>cent</span>';
      $('tune-message').textContent = `Petik hanya senar ${item.string}.`;
      $('needle').style.left = '50%';
      renderStrings();
    };
    return button;
  }));
  $('string-count').textContent = `${tuned.size} / 6 pas`;
}

function renderCatalog() {
  const categories = ['Semua', 'Major', 'Minor', '7', 'Sus', '#'];
  $('filters').replaceChildren(...categories.map(name => {
    const button = document.createElement('button');
    button.className = `filter ${filter === name ? 'active' : ''}`;
    button.textContent = name;
    button.onclick = () => { filter = name; renderCatalog(); };
    return button;
  }));
  $('chord-count').textContent = `${chords.length} bentuk`;
  const query = $('chord-search').value.trim().toLowerCase();
  const visible = chords.filter(c => (filter === 'Semua' || c.category === filter)
    && (c.name.toLowerCase().includes(query) || c.label.toLowerCase().includes(query)));
  $('chord-list').replaceChildren(...visible.map(chord => {
    const button = document.createElement('button');
    button.className = `chord-chip ${chord.label === selectedChord ? 'active' : ''}`;
    button.textContent = chord.name;
    button.title = chord.label;
    button.onclick = () => {
      selectedChord = chord.label;
      renderCatalog();
      renderChord();
      $('target-name').textContent = chord.name;
      const active = typeof isPracticeActive === 'function' && isPracticeActive();
      setTargetStatus(
        active ? 'waiting' : 'standby',
        active
          ? `Target diubah ke ${chord.name}. Petik gitar untuk mendeteksi…`
          : 'Aktifkan kamera & mikrofon, lalu petik akor target…'
      );
      if (typeof notifyPracticeChord === 'function') notifyPracticeChord();
    };
    return button;
  }));
}

function renderChord() {
  const chord = chords.find(c => c.label === selectedChord);
  if (!chord) return;
  $('chord-name').textContent = chord.name;
  $('chord-category').textContent = chord.category.toUpperCase() + (chord.quality.startsWith('sus') ? ` / ${chord.quality.toUpperCase()}` : '');
  $('chord-notes').replaceChildren(...chord.notes.map(note => {
    const el = document.createElement('span');
    el.textContent = note;
    return el;
  }));
  $('chord-instructions').textContent = chord.instructions;
  const frets = chord.strings.filter(s => s.fret > 0).map(s => s.fret);
  const base = frets.length ? Math.max(1, Math.min(...frets)) : 1;
  const board = $('fretboard');
  board.replaceChildren();
  function place(cls, x, y, text) {
    const el = document.createElement('div');
    el.className = cls;
    if (x != null) el.style.left = x + '%';
    if (y != null) el.style.top = y + '%';
    if (text != null) el.textContent = text;
    board.append(el);
    return el;
  }
  const startX = 17, stepX = 16.2;
  for (let row = 0; row < 6; row++) {
    place(`fret ${row === 0 && base === 1 ? 'nut' : ''}`, startX + row * stepX, null);
    if (row < 5) place('fret-label', startX + (row + 0.5) * stepX, 100, (base + row).toString());
  }
  chord.strings.forEach((s, index) => {
    const y = 10 + index * 16;
    const wire = place('wire', null, y);
    wire.style.height = index < 3 ? '2.2px' : '1.4px';
    const head = place(`string-head ${s.state === 'X' ? 'muted' : ''}`, 7.5, y);
    const numEl = document.createElement('span');
    numEl.className = 's-num';
    numEl.textContent = `S${s.string}`;
    const markEl = document.createElement('span');
    markEl.className = `s-mark ${s.state === 'O' ? 'open' : s.state === 'pressed' ? 'pressed' : ''}`;
    markEl.textContent = s.state === 'pressed' ? '●' : s.state;
    head.append(numEl, markEl);
    if (s.fret > 0) place('fret-dot', startX + (s.fret - base + 0.5) * stepX, y, s.finger.toString());
  });
  $('target-name').textContent = chord.name;
  if (typeof renderGuide === 'function') renderGuide();
}

function pcm64(samples) {
  const bytes = new Uint8Array(samples.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++)
    view.setInt16(i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192)
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(binary);
}

function send(data) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(data));
}

async function startTuner() {
  stopMedia();
  if (!navigator.mediaDevices?.getUserMedia)
    throw new Error('Gunakan localhost atau HTTPS agar mikrofon dapat diakses.');
  stream = await navigator.mediaDevices.getUserMedia({
    audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false},
    video: false,
  });
  context = new AudioContext();
  source = context.createMediaStreamSource(stream);
  processor = context.createScriptProcessor(4096, 1, 1);
  source.connect(processor);
  processor.connect(context.destination);
  processor.onaudioprocess = event => {
    event.outputBuffer.getChannelData(0).fill(0);
    const samples = event.inputBuffer.getChannelData(0).slice();
    if (step !== 1) return;
    tunerSamples.push(...samples);
    const count = Math.round(context.sampleRate * 1.5);
    if (tunerSamples.length > count) tunerSamples = tunerSamples.slice(-count);
    if (tunerSamples.length >= count && !tunerBusy && socket?.readyState === WebSocket.OPEN) {
      tunerBusy = true;
      send({type: 'audio', string: selectedString, sample_rate: context.sampleRate, audio: pcm64(tunerSamples)});
      setTimeout(() => { tunerBusy = false; }, 700);
    }
  };
  socket = new WebSocket(WS + '/ws/tuner');
  socket.onerror = () => error(`WebSocket tuner terputus. Pastikan backend aktif dan dapat diakses melalui ${API}.`);
  socket.onmessage = event => {
    const data = JSON.parse(event.data);
    if (data.error) { error(data.error); return; }
    tuner(data);
  };
  $('mic-indicator').classList.add('active');
  $('mic-indicator').textContent = '● Mikrofon aktif';
}

function stopMedia() {
  if (socket) { socket.onclose = null; socket.close(); socket = null; }
  if (processor) { processor.onaudioprocess = null; processor.disconnect(); processor = null; }
  if (source) { source.disconnect(); source = null; }
  if (context) { context.close(); context = null; }
  if (stream) { stream.getTracks().forEach(track => track.stop()); stream = null; }
  $('mic-indicator').classList.remove('active');
  $('mic-indicator').textContent = '● Mikrofon belum aktif';
  tunerSamples = [];
  tunerBusy = false;
}

function tuner(data) {
  if (data.string !== selectedString) return;
  $('frequency').innerHTML = `${data.frequency_hz?.toFixed(2) ?? '—'} <span>Hz</span>`;
  $('cents').innerHTML = `${data.cents == null ? '—' : (data.cents > 0 ? '+' : '') + data.cents.toFixed(1)} <span>cent</span>`;
  $('needle').style.left = `${50 + Math.max(-50, Math.min(50, data.cents || 0))}%`;
  const message = $('tune-message');
  message.textContent = data.detected ? `${data.status} · ${data.instruction}` : data.instruction;
  message.classList.toggle('good', data.status === 'In-Tune / Pas');
  if (data.status === 'In-Tune / Pas') {
    tuned.add(selectedString);
    renderStrings();
  }
}

function displayPredictedChord(label, isMatch = false) {
  const selectedObj = chords.find(c => c.label === selectedChord);
  if (isMatch && selectedObj && selectedObj.model_target === label) return selectedObj.name;
  if (label === 'A_sus') return 'Asus4 / Asus2';
  if (label === 'B_sus') return 'Bsus4 / Bsus2';
  return chords.find(c => c.label === label)?.name || label;
}

function recognition(data) {
  if (data.type === 'level') {
    const volume = Math.min(100, Math.round((data.rms / 0.12) * 100));
    $('volume-fill').style.width = volume + '%';
    $('volume-text').textContent = volume + '%';
    return;
  }
  if (data.type === 'status') {
    const isRecording = /merekam/i.test(data.status || '');
    setTargetStatus(isRecording ? 'recording' : 'waiting', data.status);
    return;
  }
  if (data.type !== 'prediction') return;
  if (!data.predicted_chord) {
    setTargetStatus('waiting', data.status);
    return;
  }
  const predName = displayPredictedChord(data.predicted_chord, Boolean(data.is_match));
  setTargetStatus(
    data.is_match ? 'correct' : 'wrong',
    data.is_match
      ? '✓ Tepat! Akor Sesuai Target'
      : `Akor terbaca ${predName}. Periksa posisi jari dan petik ulang.`
  );
  const predEl = $('prediction-name');
  predEl.classList.remove('is-empty');
  predEl.textContent = predName;
  const confPct = data.confidence * 100;
  const percent = confPct.toFixed(1);
  const confClass = confPct >= 70 ? 'conf-high' : confPct >= 40 ? 'conf-mid' : 'conf-low';
  const confText = $('confidence-text');
  const confFill = $('confidence-fill');
  confText.textContent = percent + '%';
  confText.className = confClass;
  confFill.style.width = percent + '%';
  confFill.className = confClass;
  $('latency').textContent = data.inference_ms.toFixed(0) + ' ms';
  $('top3').replaceChildren(...data.top3_predictions.map((p, i) => {
    const row = document.createElement('div');
    row.className = 'top3-row';
    const name = document.createElement('b');
    name.textContent = `0${i + 1}  ${displayPredictedChord(p.chord, Boolean(data.is_match) && i === 0)}`;
    const value = document.createElement('span');
    value.textContent = (p.confidence * 100).toFixed(1) + '%';
    row.append(name, value);
    return row;
  }));
}

async function initialize() {
  try {
    [strings, chords] = await Promise.all([get('/api/strings'), get('/api/chords')]);
    renderStrings();
    renderCatalog();
    renderChord();
    const health = await get('/api/health');
    $('server-dot').classList.add('ok');
    $('server-status').textContent = health.checkpoint_available
      ? (health.overlay_v2_available ? 'Server terhubung · Multimodal & Overlay v2 siap' : 'Server terhubung · model siap')
      : 'Server terhubung · checkpoint tidak ditemukan';
    if (!health.checkpoint_available)
      error('Checkpoint model tidak ditemukan. Periksa TRAINING_REPORTS_AUGMENTED_AUDIO/.');
  } catch (e) {
    $('server-status').textContent = 'Menunggu backend…';
    setTimeout(initialize, 3500);
  }
}

function reloadWithoutBackendQuery() {
  const url = new URL(location.href);
  url.searchParams.delete('backend');
  location.assign(url.toString());
}

$('backend-url').value = API;
$('backend-connect').onclick = () => {
  const value = $('backend-url').value.trim().replace(/\/+$/, '');
  try {
    const url = new URL(value);
    if (!['http:', 'https:'].includes(url.protocol)) throw new Error();
    localStorage.setItem('GUITARVISION_API_URL', value);
    reloadWithoutBackendQuery();
  } catch (_) {
    error('Backend URL harus berupa alamat HTTP atau HTTPS yang valid.');
  }
};
$('backend-reset').onclick = () => {
  localStorage.removeItem('GUITARVISION_API_URL');
  reloadWithoutBackendQuery();
};

document.querySelectorAll('.step').forEach(button => button.onclick = () => view(Number(button.dataset.step)));
document.querySelectorAll('[data-back]').forEach(button => button.onclick = () => view(Number(button.dataset.back)));
$('next-fret').onclick = $('skip-tuner').onclick = () => view(2);
$('chord-search').oninput = renderCatalog;
$('start-tuner').onclick = async () => {
  try {
    await startTuner();
  } catch (e) {
    stopMedia();
    error(`Mikrofon tidak tersedia: ${e.message}`);
  }
};
window.addEventListener('beforeunload', () => {
  stopMedia();
  if (typeof stopPractice === 'function') stopPractice();
});
initialize();
