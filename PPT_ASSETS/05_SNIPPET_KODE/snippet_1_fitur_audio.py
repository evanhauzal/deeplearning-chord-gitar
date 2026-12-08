def extract_audio_v2(path):
    """Ekstraksi offline; tidak dipanggil dari __getitem__ V2."""
    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=1.0)
    y = librosa.util.fix_length(y, size=AUDIO_SAMPLES)
    harmonic = librosa.effects.harmonic(y)
    mel = librosa.feature.melspectrogram(
        y=harmonic, sr=SAMPLE_RATE, n_mels=128, n_fft=2048,
        hop_length=512, fmin=60, fmax=8000, power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=1.0).astype(np.float32)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    chroma = librosa.feature.chroma_cqt(
        y=harmonic, sr=SAMPLE_RATE, n_chroma=12, hop_length=512,
    ).astype(np.float32)
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(logmel).unsqueeze(0), torch.from_numpy(chroma)
