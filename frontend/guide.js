/* Panduan fret kamera: YOLO Pose + optical flow, dengan kalibrasi manual sebagai fallback.
   Frame 640x480 dan canvas overlay sama persis; tidak ada CSS mirror/flip. */
let guideStream = null, guideSocket = null, guideTimer = null, guideBusy = false;
let guideCalibration = null, guidePending = null, guideMarks = null, guideLastFrame = 0, guideCalibrationInFlight = false;
let guideMode = 'auto';
const guideNames = ['nut senar 6', 'nut senar 1', 'fret 4 senar 6', 'fret 4 senar 1'];

function guideMessage(text, ready = false) {
  $('guide-status').textContent = text;
  $('guide-status').classList.toggle('ready', ready);
}

function drawGuide() {
  const canvas = $('guide-overlay'), ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (guideCalibration || guidePending) {
    const dots = guideCalibration || guidePending;
    dots.forEach(([x, y], index) => {
      ctx.beginPath(); ctx.arc(x * canvas.width, y * canvas.height, 7, 0, 2 * Math.PI);
      ctx.fillStyle = '#dcb26f'; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#101719'; ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.font = 'bold 15px sans-serif'; ctx.fillText(`${index+1}`, x*canvas.width+10, y*canvas.height-8);
    });
    return;
  }
  if (!guideMarks?.registered) return;
  const c = guideMarks.corners;
  if (c?.length === 4) {
    ctx.strokeStyle = 'rgba(116,197,160,.82)'; ctx.lineWidth = 2;
    ctx.beginPath(); for (const i of [0,1,3,2,0]) {
      const [x,y] = c[i]; if (i === 0) ctx.moveTo(x*canvas.width,y*canvas.height); else ctx.lineTo(x*canvas.width,y*canvas.height);
    } ctx.stroke();
    ctx.fillStyle = '#74c5a0'; ctx.font = 'bold 12px sans-serif';
    ctx.fillText('NUT', c[0][0]*canvas.width+6, c[0][1]*canvas.height-10);
  }
  for (const dot of guideMarks.points) {
    const x = dot.x * canvas.width, y = dot.y * canvas.height;
    ctx.beginPath();ctx.arc(x,y,17,0,2*Math.PI);
    ctx.fillStyle = '#dcb26f';ctx.shadowColor = '#101719';ctx.shadowBlur = 12;ctx.fill();ctx.shadowBlur = 0;
    ctx.strokeStyle = '#fff5dd';ctx.lineWidth = 2;ctx.stroke();
    ctx.fillStyle = '#161b19';ctx.font = 'bold 17px sans-serif';ctx.textAlign = 'center';ctx.textBaseline = 'middle';
    ctx.fillText(`${dot.finger}`,x,y);ctx.textAlign = 'start';ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#fff5dd';ctx.font = 'bold 11px sans-serif';ctx.fillText(`S${dot.string} · F${dot.fret}`,x+18,y-17);
  }
}

function renderGuide() {
  guideMarks = null;
  drawGuide();
  if (guideStream && !guideCalibration && !guidePending)
    guideMessage(`Memuat posisi ${chords.find(c => c.label === selectedChord)?.name || selectedChord} pada leher gitar…`);
}

async function startGuideCamera() {
  if (guideStream) return;
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('Kamera memerlukan localhost atau HTTPS');
  const camera = await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:640},height:{ideal:480},aspectRatio:{ideal:4/3}},audio:false});
  if (step !== 2) { camera.getTracks().forEach(track => track.stop()); return; }
  guideStream = camera;
  $('guide-video').srcObject = camera;
  $('guide-placeholder').classList.add('hidden');
  $('guide-indicator').textContent = '● Kamera aktif'; $('guide-indicator').classList.add('active');
  $('guide-calibrate').disabled = false;
  guideMode = 'auto';
  guideMessage('Mencari nut dan kawat fret secara otomatis. Tampilkan nut sampai fret akor.');
  $('guide-auto').disabled = false;
  guideSocket = new WebSocket(WS + '/ws/fret-guide');
  guideSocket.onmessage = event => {
    guideBusy = false;
    const data = JSON.parse(event.data);
    if (step !== 2) return;
    if (data.chord && data.chord !== selectedChord) {
      guideCalibrationInFlight = false;
      return;
    }
    if (guideCalibration) return;
    // Jawaban frame sebelum empat klik jangan membatalkan kalibrasi yang menunggu dikirim.
    if (guidePending && !guideCalibrationInFlight) return;
    guideCalibrationInFlight = false;
    guidePending = null;
    guideMarks = data.registered ? data : null;
    guideLastFrame = Date.now();
    if (data.mode) guideMode = data.mode;
    $('guide-indicator').textContent = data.registered
      ? `● Panduan ${data.mode === 'auto' ? 'otomatis' : 'manual'}`
      : `● Kamera aktif / ${guideMode === 'auto' ? 'mencari otomatis' : 'kalibrasi manual'}`;
    guideMessage(data.status || 'Kamera membutuhkan kalibrasi ulang.', Boolean(data.registered));
    const provider = data.detector?.provider || 'belum dimuat';
    $('guide-status').title = data.timing_ms
      ? `Backend: ${API} · Alasan: ${data.reason || '-'} · ONNX: ${provider} · total ${data.timing_ms.total} ms · tracking ${data.timing_ms.tracking} ms · guard ${data.timing_ms.guard} ms`
      : `Backend: ${API} · Alasan: ${data.reason || '-'} · ONNX: ${provider}`;
    drawGuide();
  };
  guideSocket.onerror = () => { guideBusy = false; guideMarks = null; drawGuide(); guideMessage(`Koneksi panduan terputus. Periksa backend di ${API}.`); };
  guideSocket.onclose = () => { if (step === 2 && guideStream) guideMessage('Koneksi panduan terputus. Muat ulang halaman dan coba lagi.'); };
  const capture = document.createElement('canvas'); capture.width = 640; capture.height = 480;
  guideTimer = setInterval(() => {
    if (guideMarks && Date.now() - guideLastFrame > 2500) { guideMarks = null; drawGuide(); guideMessage('Pelacakan tertunda; titik disembunyikan. Tahan gitar atau kalibrasi ulang.'); }
    if (guideBusy || guideSocket?.readyState !== WebSocket.OPEN || $('guide-video').readyState < 2 || guideCalibration) return;
    capture.getContext('2d').drawImage($('guide-video'), 0, 0, 640, 480);
    const payload = {type:'frame', chord:selectedChord, mode:guideMode, image:capture.toDataURL('image/jpeg',.86).split(',')[1]};
    if (guidePending) payload.corners = guidePending;
    guideBusy = true;
    guideCalibrationInFlight = Boolean(payload.corners);
    guideSocket.send(JSON.stringify(payload));
  }, 100);
}

function stopGuide() {
  if (guideTimer) clearInterval(guideTimer); guideTimer = null;
  if (guideSocket) { guideSocket.onclose = null; guideSocket.close(); guideSocket = null; }
  if (guideStream) { guideStream.getTracks().forEach(track => track.stop()); guideStream = null; }
  $('guide-video').srcObject = null;
  $('guide-placeholder').classList.remove('hidden');
  $('guide-indicator').textContent = '● Kamera belum aktif'; $('guide-indicator').classList.remove('active');
  $('guide-calibrate').disabled = true;
  $('guide-auto').disabled = true;
  $('guide-overlay').classList.remove('calibrating');
  guideBusy = guideCalibrationInFlight = false; guideCalibration = guidePending = guideMarks = null; guideMode = 'auto';
  guideMessage('Mode otomatis akan mencari nut dan fret. Kalibrasi 4 titik tersedia sebagai cadangan.');
  drawGuide();
}

$('guide-activate').onclick = () => startGuideCamera().catch(e => {
  stopGuide(); error(`Kamera panduan tidak tersedia: ${e.message}. Periksa izin kamera browser.`);
});
$('guide-calibrate').onclick = () => {
  if (!guideStream) return;
  guideMode = 'manual'; guideMarks = null; guidePending = null; guideCalibration = [];
  $('guide-overlay').classList.add('calibrating');
  guideMessage(`Klik ${guideNames[0]} pada video. Jauhkan tangan dari fretboard.`); drawGuide();
};
$('guide-auto').onclick = () => {
  if (!guideStream) return;
  guideMode = 'auto'; guideCalibration = guidePending = guideMarks = null;
  $('guide-overlay').classList.remove('calibrating');
  guideMessage('Mencari ulang nut dan kawat fret secara otomatis. Jauhkan tangan sebentar.');
  drawGuide();
};
$('guide-overlay').onpointerdown = event => {
  if (!guideCalibration) return;
  const rect = event.currentTarget.getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
  if (!(x > 0 && x < 1 && y > 0 && y < 1)) return;
  guideCalibration.push([x,y]);
  if (guideCalibration.length === 4) {
    guidePending = guideCalibration; guideCalibration = null;
    $('guide-overlay').classList.remove('calibrating');
    guideMessage('Memeriksa empat titik dan detail gitar…');
  } else guideMessage(`Klik ${guideNames[guideCalibration.length]} pada video.`);
  drawGuide();
};
