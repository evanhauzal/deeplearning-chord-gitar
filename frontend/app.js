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
let tuned = new Set(), filter = 'Semua', stream = null, context = null, source = null, processor = null, socket = null, timer = null, tunerSamples = [], tunerBusy = false;

function error(message) { const box = $('alert'); box.textContent = message; box.classList.remove('hidden'); clearTimeout(box._timeout); box._timeout = setTimeout(() => box.classList.add('hidden'), 6500); }
async function get(path) {
  const response = await fetch(API + path, {headers: {'ngrok-skip-browser-warning': 'true'}});
  if (!response.ok) throw new Error(`API ${response.status}: ${path}`);
  return response.json();
}
function view(number) {
  stopMedia(); stopGuide(); step = number;
  document.querySelectorAll('.stage').forEach((section, index) => section.classList.toggle('hidden', index !== number - 1));
  document.querySelectorAll('.step').forEach((item, index) => { item.classList.toggle('active', index === number - 1); item.classList.toggle('done', index < number - 1); });
  document.querySelector('.session-id').textContent = `0${number} / 03`;
  if (number === 3) { const chord = chords.find(c => c.label === selectedChord); $('target-name').textContent = chord?.name || selectedChord; }
  if (number === 2 && chords.length) startGuideCamera().catch(e => {
    stopGuide(); error(`Kamera panduan tidak tersedia: ${e.message}. Periksa izin kamera browser.`);
  });
  window.scrollTo({top: 0, behavior: 'smooth'});
}
function renderStrings() {
  $('string-list').replaceChildren(...strings.map(item => {
    const button = document.createElement('button'); button.className = `string-row ${item.string === selectedString ? 'active' : ''} ${tuned.has(item.string) ? 'tuned' : ''}`;
    button.innerHTML = `<span class="number">${item.number.toString().padStart(2,'0')}</span><span class="name">${item.string}</span><span class="hz">${item.frequency_hz.toFixed(2)} Hz</span><span class="check">✓</span>`;
    button.onclick = () => { selectedString = item.string; tunerSamples = []; $('tuner-note').innerHTML = `${item.string.slice(0,-1)}<span>${item.string.slice(-1)}</span>`; $('tuner-target').textContent = `TARGET ${item.frequency_hz.toFixed(2)} Hz`; $('frequency').innerHTML = '— <span>Hz</span>'; $('cents').innerHTML = '— <span>cent</span>'; $('tune-message').textContent = `Petik hanya senar ${item.string}.`; $('needle').style.left = '50%'; renderStrings(); };
    return button;
  })); $('string-count').textContent = `${tuned.size} / 6 pas`;
}
function renderCatalog() {
  const categories = ['Semua','Major','Minor','7','Sus','#'];
  $('filters').replaceChildren(...categories.map(name => { const button = document.createElement('button'); button.className = `filter ${filter === name ? 'active' : ''}`; button.textContent = name; button.onclick = () => { filter = name; renderCatalog(); }; return button; }));
  const query = $('chord-search').value.trim().toLowerCase();
  const visible = chords.filter(c => (filter === 'Semua' || c.category === filter) && (c.name.toLowerCase().includes(query) || c.label.toLowerCase().includes(query)));
  $('chord-list').replaceChildren(...visible.map(chord => { const button = document.createElement('button'); button.className = `chord-chip ${chord.label === selectedChord ? 'active' : ''}`; button.textContent = chord.name; button.title = chord.label; button.onclick = () => { selectedChord = chord.label; renderCatalog(); renderChord(); }; return button; }));
}
function renderChord() {
  const chord = chords.find(c => c.label === selectedChord); if (!chord) return;
  $('chord-name').textContent = chord.name; $('chord-category').textContent = chord.category.toUpperCase() + (chord.quality.startsWith('sus') ? ` / ${chord.quality.toUpperCase()}` : '');
  $('chord-notes').replaceChildren(...chord.notes.map(note => { const el = document.createElement('span'); el.textContent = note; return el; }));
  $('chord-instructions').textContent = chord.instructions;
  const frets = chord.strings.filter(s => s.fret > 0).map(s => s.fret); const base = Math.max(1, Math.min(...frets));
  const board = $('fretboard'); board.replaceChildren();
  function place(cls, x, y, text) { const el = document.createElement('div'); el.className = cls; el.style.left = x + '%'; el.style.top = y + '%'; if (text != null) el.textContent = text; board.append(el); }
  chord.strings.forEach((s, index) => { const x = 8 + index * 16.8; place('wire',x,0); place(`string-head ${s.state === 'X' ? 'muted' : ''}`,x,0,s.state === 'pressed' ? s.string.toString() : s.state); if (s.fret > 0) place('fret-dot',x,24 + (s.fret - base + .5)*18, s.finger.toString()); });
  for(let row=0; row<5; row++) { place(`fret ${row === 0 && base === 1 ? 'nut' : ''}`,0,24+row*18); place('fret-label',-3,24+(row+.5)*18,(base+row).toString()); }
  renderGuide();
}
function pcm64(samples) {
  const bytes = new Uint8Array(samples.length * 2); const view = new DataView(bytes.buffer);
  for(let i=0;i<samples.length;i++) view.setInt16(i*2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
  let binary = ''; for(let i=0;i<bytes.length;i+=8192) binary += String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(binary);
}
function send(data) { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(data)); }
async function startMedia(withVideo) {
  stopMedia();
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('Gunakan localhost atau HTTPS agar kamera/mikrofon dapat diakses.');
  stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation:false, noiseSuppression:false, autoGainControl:false}, video: withVideo ? {facingMode:'environment',width:{ideal:640},height:{ideal:480}} : false});
  context = new AudioContext(); source = context.createMediaStreamSource(stream);
  processor = context.createScriptProcessor(4096, 1, 1); source.connect(processor); processor.connect(context.destination);
  // Output harus tetap senyap untuk menghindari feedback dari speaker.
  processor.onaudioprocess = event => { event.outputBuffer.getChannelData(0).fill(0); const samples = event.inputBuffer.getChannelData(0).slice();
    if (step === 1 && !withVideo) {
      tunerSamples.push(...samples); const count = Math.round(context.sampleRate * 1.5);
      if (tunerSamples.length > count) tunerSamples = tunerSamples.slice(-count);
      if (tunerSamples.length >= count && !tunerBusy && socket?.readyState === WebSocket.OPEN) { tunerBusy = true; send({type:'audio',string:selectedString,sample_rate:context.sampleRate,audio:pcm64(tunerSamples)}); setTimeout(() => tunerBusy = false, 700); }
    } else if (step === 3 && withVideo) send({type:'audio',sample_rate:context.sampleRate,audio:pcm64(samples)});
  };
  socket = new WebSocket(WS + (withVideo ? '/ws/recognize' : '/ws/tuner'));
  socket.onopen = () => { if(withVideo) send({type:'target',target:selectedChord}); };
  socket.onerror = () => error(`WebSocket terputus. Pastikan backend aktif dan dapat diakses melalui ${API}.`);
  socket.onmessage = event => { const data = JSON.parse(event.data); if(data.error) { error(data.error); return; } if(withVideo) recognition(data); else tuner(data); };
  if(withVideo) { $('camera').srcObject = stream; $('camera-placeholder').classList.add('hidden'); $('camera-indicator').classList.add('active'); $('camera-indicator').textContent = '● Kamera & mikrofon aktif';
    const canvas = document.createElement('canvas'); canvas.width = 480; canvas.height = 360;
    timer = setInterval(() => { if($('camera').readyState >= 2) { canvas.getContext('2d').drawImage($('camera'),0,0,480,360); send({type:'frame',image:canvas.toDataURL('image/jpeg',.67).split(',')[1]}); } }, 550);
  } else { $('mic-indicator').classList.add('active'); $('mic-indicator').textContent = '● Mikrofon aktif'; }
}
function stopMedia() {
  if(timer) clearInterval(timer); timer = null;
  if(socket) { socket.onclose = null; socket.close(); socket = null; }
  if(processor) { processor.onaudioprocess = null; processor.disconnect(); processor = null; }
  if(source) { source.disconnect(); source = null; }
  if(context) { context.close(); context = null; }
  if(stream) { stream.getTracks().forEach(track => track.stop()); stream = null; }
  $('camera').srcObject = null; $('camera-placeholder').classList.remove('hidden'); $('camera-indicator').classList.remove('active'); $('camera-indicator').textContent = '● Kamera belum aktif';
  $('mic-indicator').classList.remove('active'); $('mic-indicator').textContent = '● Mikrofon belum aktif'; tunerSamples = []; tunerBusy = false;
}
function tuner(data) {
  if(data.string !== selectedString) return;
  $('frequency').innerHTML = `${data.frequency_hz?.toFixed(2) ?? '—'} <span>Hz</span>`;
  $('cents').innerHTML = `${data.cents == null ? '—' : (data.cents > 0 ? '+' : '') + data.cents.toFixed(1)} <span>cent</span>`;
  $('needle').style.left = `${50 + Math.max(-50,Math.min(50,data.cents || 0))}%`;
  const message = $('tune-message'); message.textContent = data.detected ? `${data.status} · ${data.instruction}` : data.instruction;
  message.classList.toggle('good',data.status === 'In-Tune / Pas');
  if(data.status === 'In-Tune / Pas') { tuned.add(selectedString); renderStrings(); }
}
function recognition(data) {
  if(data.type === 'level') { const volume = Math.min(100,Math.round((data.rms/.12)*100)); $('volume-fill').style.width = volume + '%'; $('volume-text').textContent = volume + '%'; return; }
  if(data.type === 'status') { $('match-badge').className = 'match-badge waiting'; $('match-badge').textContent = data.status; return; }
  if(data.type !== 'prediction') return;
  const badge = $('match-badge');
  if(!data.predicted_chord) { badge.className = 'match-badge waiting'; badge.textContent = data.status; return; }
  badge.className = `match-badge ${data.is_match ? 'correct' : 'wrong'}`;
  badge.textContent = data.is_match ? '✓ Tepat! Akor Sesuai Target' : `Akor terbaca ${chords.find(c=>c.label===data.predicted_chord)?.name || data.predicted_chord}. Periksa posisi jari dan petik ulang.`;
  $('prediction-name').textContent = chords.find(c=>c.label===data.predicted_chord)?.name || data.predicted_chord;
  const percent = (data.confidence * 100).toFixed(1); $('confidence-text').textContent = percent + '%'; $('confidence-fill').style.width = percent + '%';
  $('latency').textContent = data.inference_ms.toFixed(0) + ' ms';
  $('top3').replaceChildren(...data.top3_predictions.map((p,i) => { const row = document.createElement('div'); row.className='top3-row'; const name=document.createElement('b'); name.textContent=`0${i+1}  ${chords.find(c=>c.label===p.chord)?.name || p.chord}`; const value=document.createElement('span'); value.textContent=(p.confidence*100).toFixed(1)+'%'; row.append(name,value); return row; }));
}
async function initialize() {
  try { [strings,chords] = await Promise.all([get('/api/strings'),get('/api/chords')]); renderStrings(); renderCatalog(); renderChord(); const health=await get('/api/health'); $('server-dot').classList.add('ok'); $('server-status').textContent=health.checkpoint_available?'Server terhubung · model siap':'Server terhubung · checkpoint tidak ditemukan'; if(!health.checkpoint_available) error('Checkpoint model tidak ditemukan. Periksa TRAINING_REPORTS_AUGMENTED_AUDIO/.'); }
  catch(e) { $('server-status').textContent='Menunggu backend…'; setTimeout(initialize, 3500); }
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
document.querySelectorAll('.step').forEach(button=>button.onclick=()=>view(Number(button.dataset.step)));
document.querySelectorAll('[data-back]').forEach(button=>button.onclick=()=>view(Number(button.dataset.back)));
$('next-fret').onclick=$('skip-tuner').onclick=()=>view(2);
$('start-practice').onclick=()=>view(3);
$('chord-search').oninput=renderCatalog;
$('start-tuner').onclick=async()=>{ try { await startMedia(false); } catch(e) { stopMedia(); error(`Mikrofon tidak tersedia: ${e.message}`); } };
$('activate-live').onclick=async()=>{ try { await startMedia(true); } catch(e) { stopMedia(); error(`Kamera/mikrofon tidak tersedia: ${e.message}. Periksa izin browser dan tutup aplikasi lain.`); } };
window.addEventListener('beforeunload', () => { stopMedia(); stopGuide(); });
initialize();
