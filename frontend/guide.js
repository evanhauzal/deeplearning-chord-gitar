/* Sesi latihan gabungan: OverlayV2 (YOLO Pose v2 + taper homography) + Deteksi Multimodal.
   Frame 640x480 diambil langsung dari <video> bersih (tanpa canvas overlay); tidak ada mirror/flip. */
let guideStream = null, guideSocket = null, guideTimer = null, guideBusy = false;
let guideContext = null, guideSource = null, guideProcessor = null;
let guideCalibration = null, guidePending = null, guideMarks = null, guideLastFrame = 0, guideCalibrationInFlight = false;
let guideMode = 'auto';
const guideNames = ['nut senar 6', 'nut senar 1', 'fret 4 senar 6', 'fret 4 senar 1'];
const FINGER_FILL = {
  1: '#43e8ff',
  2: '#ffd64b',
  3: '#ff86bc',
  4: '#c6a6ff',
};

function isPracticeActive() {
  return Boolean(guideStream);
}

function guideMessage(text, state = 'idle') {
  const mode = state === true ? 'ready' : (state === false ? 'idle' : state);
  const el = $('guide-status');
  if (!el) return;
  el.textContent = text;
  el.classList.toggle('ready', mode === 'ready');
  el.classList.toggle('calibrating', mode === 'calibrating');
  el.classList.toggle('warning', mode === 'warning');
}

function syncGuideModeUI(mode = guideMode) {
  const pill = $('guide-mode-pill');
  if (pill) {
    pill.textContent = mode === 'manual' ? 'MANUAL · 4 PT' : 'AUTO · V2';
    pill.className = `pill ${mode === 'manual' ? 'neutral' : 'amber'}`;
  }
  const autoBtn = $('guide-auto');
  const calBtn = $('guide-calibrate');
  if (autoBtn) autoBtn.classList.toggle('btn-mode-active', mode !== 'manual');
  if (calBtn) calBtn.classList.toggle('btn-mode-active', mode === 'manual');
}

function updateCameraReticle({visible = true, state = 'searching', pill = '', telemetry = ''} = {}) {
  const box = $('cam-reticle');
  if (!box) return;
  box.classList.toggle('hidden', !visible);
  box.classList.toggle('is-locked', state === 'locked');
  box.classList.toggle('is-warning', state === 'warning');
  box.classList.toggle('is-calibrating', state === 'calibrating');
  box.classList.toggle('need-nut', state === 'need-nut');
  const pillEl = $('reticle-pill');
  if (pillEl && pill) pillEl.textContent = pill;
  const telEl = $('reticle-telemetry');
  if (telEl && telemetry) telEl.textContent = telemetry;
}

function drawGuide() {
  const canvas = $('guide-overlay'), ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (guideCalibration || guidePending) {
    const dots = guideCalibration || guidePending;
    dots.forEach(([x, y], index) => {
      ctx.beginPath();
      ctx.arc(x * canvas.width, y * canvas.height, 6, 0, 2 * Math.PI);
      ctx.fillStyle = '#dcb26f';
      ctx.fill();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = '#101719';
      ctx.stroke();
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 13px sans-serif';
      ctx.fillText(`${index + 1}`, x * canvas.width + 9, y * canvas.height - 6);
    });
    return;
  }
  if (!guideMarks?.registered) return;

  let radius = 10;
  const c = guideMarks.corners;
  if (c?.length === 4) {
    const nutSpan = Math.hypot((c[1][0] - c[0][0]) * canvas.width, (c[1][1] - c[0][1]) * canvas.height);
    if (Number.isFinite(nutSpan) && nutSpan > 10) {
      radius = Math.max(7, Math.min(12, Math.round((nutSpan / 5) * 0.42)));
    }
  }

  for (const dot of guideMarks.points) {
    const x = dot.x * canvas.width, y = dot.y * canvas.height;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = FINGER_FILL[dot.finger] || '#dcb26f';
    ctx.shadowColor = 'rgba(10, 16, 18, 0.85)';
    ctx.shadowBlur = 6;
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#101719';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.fillStyle = '#101719';
    ctx.font = `bold ${Math.max(10, Math.round(radius * 1.15))}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${dot.finger}`, x, y + 0.5);
    ctx.textAlign = 'start';
    ctx.textBaseline = 'alphabetic';
  }
}

function renderGuide() {
  guideMarks = null;
  drawGuide();
  if (guideStream && !guideCalibration && !guidePending)
    guideMessage(`Memuat posisi ${chords.find(c => c.label === selectedChord)?.name || selectedChord} pada leher gitar…`);
}

function notifyPracticeChord() {
  if (guideSocket?.readyState === WebSocket.OPEN) {
    guideSocket.send(JSON.stringify({
      type: 'target',
      target: selectedChord,
      mode: guideMode,
      hide_on_touch: Boolean($('hide-on-touch')?.checked),
    }));
  }
}

function notifyPracticeConfig(reset = false) {
  if (guideSocket?.readyState === WebSocket.OPEN) {
    guideSocket.send(JSON.stringify({
      type: 'config',
      mode: guideMode,
      hide_on_touch: Boolean($('hide-on-touch')?.checked),
      reset,
    }));
  }
}

async function startPractice() {
  if (guideStream) return;
  if (!navigator.mediaDevices?.getUserMedia)
    throw new Error('Gunakan localhost atau HTTPS agar kamera dan mikrofon dapat diakses.');
  const media = await navigator.mediaDevices.getUserMedia({
    audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false},
    video: {facingMode: 'environment', width: {ideal: 640}, height: {ideal: 480}, aspectRatio: {ideal: 4 / 3}},
  });
  if (step !== 2) {
    media.getTracks().forEach(track => track.stop());
    return;
  }
  guideStream = media;
  $('guide-video').srcObject = media;
  $('guide-placeholder').classList.add('hidden');
  updateCameraReticle({
    visible: true,
    state: 'need-nut',
    pill: 'Masukkan nut + sedikit headstock & fret 1–7 ke dalam batas',
    telemetry: 'Nut 0/1 · Fret 0/4',
  });
  $('guide-indicator').textContent = '● Kamera & mic aktif';
  $('guide-indicator').classList.add('active');
  const liveBtn = $('activate-live');
  liveBtn.disabled = false;
  liveBtn.textContent = '■  Matikan Kamera & Mikrofon';
  liveBtn.classList.remove('btn-primary');
  liveBtn.classList.add('btn-secondary', 'btn-active-live');
  $('guide-calibrate').disabled = false;
  $('guide-auto').disabled = false;
  guideMode = 'auto';
  syncGuideModeUI('auto');
  guideMessage('Mencari nut dan kawat fret secara otomatis (Overlay v2)…', 'idle');
  if (typeof setTargetStatus === 'function') {
    setTargetStatus('waiting', 'Menunggu petikan gitar…');
  } else {
    $('match-badge').className = 'match-badge waiting';
    $('match-badge').textContent = 'Menunggu petikan gitar…';
  }

  guideContext = new AudioContext();
  guideSource = guideContext.createMediaStreamSource(media);
  guideProcessor = guideContext.createScriptProcessor(4096, 1, 1);
  guideSource.connect(guideProcessor);
  guideProcessor.connect(guideContext.destination);
  guideProcessor.onaudioprocess = event => {
    // Output harus tetap senyap agar tidak memicu feedback speaker.
    event.outputBuffer.getChannelData(0).fill(0);
    if (step !== 2 || guideSocket?.readyState !== WebSocket.OPEN) return;
    const samples = event.inputBuffer.getChannelData(0).slice();
    guideSocket.send(JSON.stringify({
      type: 'audio',
      sample_rate: guideContext.sampleRate,
      audio: pcm64(samples),
    }));
  };

  guideSocket = new WebSocket(WS + '/ws/practice');
  guideSocket.onopen = () => {
    notifyPracticeChord();
  };
  guideSocket.onmessage = event => {
    const data = JSON.parse(event.data);
    if (step !== 2) return;
    if (data.error) {
      error(data.error);
      return;
    }
    if (data.type !== 'guide') {
      recognition(data);
      return;
    }
    guideBusy = false;
    if (data.chord && data.chord !== selectedChord) {
      guideCalibrationInFlight = false;
      return;
    }
    if (guideCalibration) return;
    if (guidePending && !guideCalibrationInFlight) return;
    guideCalibrationInFlight = false;
    guidePending = null;
    guideMarks = data.registered ? data : null;
    guideLastFrame = Date.now();
    if (data.mode) guideMode = data.mode;
    syncGuideModeUI(guideMode);
    $('guide-indicator').textContent = data.registered
      ? `● Overlay ${data.mode === 'auto' ? 'terkunci' : 'manual'} · Mic aktif`
      : `● Live / ${guideMode === 'auto' ? 'mencari fretboard' : 'kalibrasi'}`;
    guideMessage(data.status || 'Arahkan kamera ke leher gitar.', data.registered ? 'ready' : 'idle');
    const det = data.detector || {};
    const nutCount = Number(det.nut ?? det.raw_nut ?? 0);
    const fretCount = Number(det.fret ?? det.raw_fret ?? 0);
    const tel = guideMode === 'manual'
      ? (data.registered ? 'Manual 4 Titik ✓' : 'Mode Manual')
      : `Nut ${nutCount >= 1 ? '1 ✓' : '0/1'} · Fret ${fretCount >= 4 ? fretCount + ' ✓' : fretCount + '/4'}`;
    if (data.registered) {
      updateCameraReticle({
        visible: true,
        state: 'locked',
        pill: data.reason === 'recovery'
          ? '● Memulihkan kunci · jaga leher gitar dalam batas'
          : '● Terkunci · jaga posisi di dalam batas sudut',
        telemetry: tel,
      });
    } else if (data.reason === 'unsafe_framing') {
      updateCameraReticle({
        visible: true,
        state: 'warning',
        pill: 'Terlalu dekat tepi frame — geser masuk batas sudut',
        telemetry: tel,
      });
    } else if (data.reason === 'playing_area_blocked') {
      updateCameraReticle({
        visible: true,
        state: 'locked',
        pill: 'Jari menutup fret (mode sembunyikan aktif)',
        telemetry: tel,
      });
    } else if (nutCount === 0 && fretCount === 0) {
      updateCameraReticle({
        visible: true,
        state: 'need-nut',
        pill: 'Tempatkan leher gitar di zona batas & tambah cahaya',
        telemetry: tel,
      });
    } else if (nutCount === 0) {
      updateCameraReticle({
        visible: true,
        state: 'need-nut',
        pill: 'Nut + sedikit headstock belum masuk batas NUT',
        telemetry: tel,
      });
    } else if (fretCount < 4) {
      updateCameraReticle({
        visible: true,
        state: 'searching',
        pill: `Baru ${fretCount}/4 fret terlihat — tampilkan fret 1–7 di zona`,
        telemetry: tel,
      });
    } else {
      updateCameraReticle({
        visible: true,
        state: 'searching',
        pill: 'Tahan posisi gitar sebentar agar overlay mengunci…',
        telemetry: tel,
      });
    }
    const provider = det.provider || 'belum dimuat';
    $('guide-status').title = data.timing_ms
      ? `Backend: ${API} · Alasan: ${data.reason || '-'} · Readiness: ${data.readiness || '-'} · Touching: ${Boolean(data.touching)} · Detektor: ${provider} · total ${data.timing_ms.total} ms`
      : `Backend: ${API} · Alasan: ${data.reason || '-'} · Detektor: ${provider}`;
    drawGuide();
  };
  guideSocket.onerror = () => {
    guideBusy = false;
    guideMarks = null;
    drawGuide();
    updateCameraReticle({visible: Boolean(guideStream), state: 'warning', pill: 'Koneksi backend latihan terputus'});
    guideMessage(`Koneksi latihan terputus. Periksa backend di ${API}.`, 'warning');
  };
  guideSocket.onclose = () => {
    if (step === 2 && guideStream) guideMessage('Koneksi latihan terputus. Tekan tombol untuk menyambung ulang.', 'warning');
  };

  const capture = document.createElement('canvas');
  capture.width = 640;
  capture.height = 480;
  guideTimer = setInterval(() => {
    if (guideMarks && Date.now() - guideLastFrame > 2500) {
      guideMarks = null;
      drawGuide();
      guideMessage('Pelacakan tertunda; tahan gitar atau kalibrasi ulang.');
    }
    if (guideBusy || guideSocket?.readyState !== WebSocket.OPEN || $('guide-video').readyState < 2 || guideCalibration) return;
    // Ambil frame bersih langsung dari <video>, tanpa menggambar overlay canvas.
    capture.getContext('2d').drawImage($('guide-video'), 0, 0, 640, 480);
    const payload = {
      type: 'frame',
      chord: selectedChord,
      mode: guideMode,
      hide_on_touch: Boolean($('hide-on-touch')?.checked),
      image: capture.toDataURL('image/jpeg', 0.82).split(',')[1],
    };
    if (guidePending) payload.corners = guidePending;
    guideBusy = true;
    guideCalibrationInFlight = Boolean(payload.corners);
    guideSocket.send(JSON.stringify(payload));
  }, 120);
}

function stopPractice() {
  if (guideTimer) clearInterval(guideTimer);
  guideTimer = null;
  if (guideSocket) {
    guideSocket.onclose = null;
    guideSocket.close();
    guideSocket = null;
  }
  if (guideProcessor) {
    guideProcessor.onaudioprocess = null;
    guideProcessor.disconnect();
    guideProcessor = null;
  }
  if (guideSource) {
    guideSource.disconnect();
    guideSource = null;
  }
  if (guideContext) {
    guideContext.close();
    guideContext = null;
  }
  if (guideStream) {
    guideStream.getTracks().forEach(track => track.stop());
    guideStream = null;
  }
  $('guide-video').srcObject = null;
  $('guide-placeholder').classList.remove('hidden');
  updateCameraReticle({visible: false});
  $('guide-indicator').textContent = '● Kamera & mic belum aktif';
  $('guide-indicator').classList.remove('active');
  const liveBtn = $('activate-live');
  liveBtn.disabled = false;
  liveBtn.textContent = '◉  Aktifkan Kamera & Mikrofon';
  liveBtn.classList.add('btn-primary');
  liveBtn.classList.remove('btn-outline', 'btn-secondary', 'btn-active-live');
  $('guide-calibrate').disabled = true;
  $('guide-auto').disabled = true;
  $('guide-overlay').classList.remove('calibrating');
  $('volume-fill').style.width = '0%';
  $('volume-text').textContent = '0%';
  guideBusy = guideCalibrationInFlight = false;
  guideCalibration = guidePending = guideMarks = null;
  guideMode = 'auto';
  syncGuideModeUI('auto');
  guideMessage('Overlay v2 akan mencari nut dan fret secara otomatis. Kalibrasi 4 titik tersedia sebagai cadangan.', 'idle');
  if (typeof setTargetStatus === 'function') {
    setTargetStatus('standby', 'Aktifkan kamera & mikrofon, lalu petik akor target…');
  }
  drawGuide();
}

$('activate-live').onclick = () => {
  if (guideStream) {
    stopPractice();
    return;
  }
  const liveBtn = $('activate-live');
  liveBtn.disabled = true;
  liveBtn.textContent = '◐  Menghubungkan kamera & mic…';
  startPractice().catch(e => {
    stopPractice();
    error(`Kamera/mikrofon tidak tersedia: ${e.message}. Periksa izin browser dan tutup aplikasi lain.`);
  });
};

$('guide-calibrate').onclick = () => {
  if (!guideStream) return;
  guideMode = 'manual';
  syncGuideModeUI('manual');
  guideMarks = null;
  guidePending = null;
  guideCalibration = [];
  $('guide-overlay').classList.add('calibrating');
  updateCameraReticle({
    visible: true,
    state: 'calibrating',
    pill: `Klik ${guideNames[0]} pada video`,
    telemetry: 'Langkah 1/4',
  });
  guideMessage(`Langkah 1/4: Klik ${guideNames[0]} pada video. Jauhkan tangan dari fretboard.`, 'calibrating');
  drawGuide();
};

$('guide-auto').onclick = () => {
  if (!guideStream) return;
  guideMode = 'auto';
  syncGuideModeUI('auto');
  guideCalibration = guidePending = guideMarks = null;
  $('guide-overlay').classList.remove('calibrating');
  notifyPracticeConfig(true);
  updateCameraReticle({
    visible: true,
    state: 'need-nut',
    pill: 'Mencari ulang nut & fret 1–7 di dalam batas…',
    telemetry: 'Nut 0/1 · Fret 0/4',
  });
  guideMessage('Mencari ulang nut dan kawat fret dengan Overlay v2…', 'idle');
  drawGuide();
};

$('hide-on-touch').onchange = () => {
  notifyPracticeConfig(false);
};

$('guide-overlay').onpointerdown = event => {
  if (!guideCalibration) return;
  const rect = event.currentTarget.getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width;
  const y = (event.clientY - rect.top) / rect.height;
  if (!(x > 0 && x < 1 && y > 0 && y < 1)) return;
  guideCalibration.push([x, y]);
  if (guideCalibration.length === 4) {
    guidePending = guideCalibration;
    guideCalibration = null;
    $('guide-overlay').classList.remove('calibrating');
    updateCameraReticle({
      visible: true,
      state: 'searching',
      pill: 'Memeriksa 4 titik kalibrasi…',
      telemetry: 'Manual 4/4',
    });
    guideMessage('Memeriksa empat titik dan detail gitar…', 'idle');
  } else {
    updateCameraReticle({
      visible: true,
      state: 'calibrating',
      pill: `Klik ${guideNames[guideCalibration.length]} pada video`,
      telemetry: `Langkah ${guideCalibration.length + 1}/4`,
    });
    guideMessage(`Langkah ${guideCalibration.length + 1}/4: Klik ${guideNames[guideCalibration.length]} pada video.`, 'calibrating');
  }
  drawGuide();
};
