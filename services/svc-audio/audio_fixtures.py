from __future__ import annotations

import io
import math
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

_TTS_CACHE: dict[str, object] = {}
_WAV_FIXTURE_CACHE: dict[tuple[bool, int], bytes] = {}


def _synth_spoken_english(text: str, seed: int = 42) -> tuple[np.ndarray, int]:
    """Synthesizes clean 16 kHz spoken audio via Meta's lightweight 145MB `facebook/mms-tts-eng` VITS model."""
    if "model" not in _TTS_CACHE:
        _TTS_CACHE["tok"] = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
        _TTS_CACHE["model"] = VitsModel.from_pretrained("facebook/mms-tts-eng").eval()
    tok = _TTS_CACHE["tok"]
    tts = _TTS_CACHE["model"]
    inputs = tok(text, return_tensors="pt")
    torch.manual_seed(seed)
    with torch.no_grad():
        wav = tts(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
    peak = max(float(np.max(np.abs(wav))), 1e-4)
    wav = (wav / peak) * 0.72
    return wav, int(tts.config.sampling_rate)


def build_industrial_incident_call_wav(
    *,
    inject_acoustic_fault: bool = True,
    seed: int = 42,
) -> bytes:
    """
    Builds a 2-channel stereo 16 kHz operational call recording (.wav):
      - Turn 1 (Ch-L, Operator): "Line four turbine check. Pressure and temperature are nominal."
      - Mid-Call Window (~5.2s..8.2s): Either quiet room hum (inject_acoustic_fault=False) OR
        an emergency swept alarm siren + metallic bearing screech burst (inject_acoustic_fault=True).
      - Turn 2 (Ch-R, Technician, deeper baritone voice): "Warning, main bearing vibration spiked on line four. Shutting down the valve now."
    """
    cache_key = (inject_acoustic_fault, seed)
    if cache_key in _WAV_FIXTURE_CACHE:
        return _WAV_FIXTURE_CACHE[cache_key]

    rng = np.random.default_rng(seed)
    sr = 16000

    turn1, sr_tts = _synth_spoken_english(
        "Line four turbine check. Pressure and temperature are nominal.",
        seed=seed,
    )
    turn2_raw, _ = _synth_spoken_english(
        "Warning, main bearing vibration spiked on line four. Shutting down the valve now.",
        seed=seed + 7,
    )
    if sr_tts != sr:
        turn1 = resample_poly(turn1, sr, sr_tts).astype(np.float32)
        turn2_raw = resample_poly(turn2_raw, sr, sr_tts).astype(np.float32)

    # Shift Speaker 2 pitch/timbre slightly lower (~12% deeper baritone)
    turn2 = resample_poly(turn2_raw, 112, 100).astype(np.float32)
    turn2 = (turn2 / max(float(np.max(np.abs(turn2))), 1e-4)) * 0.74

    pad_lead = int(0.35 * sr)
    gap_1 = int(0.85 * sr)
    mid_len = int(3.00 * sr)
    gap_2 = int(0.85 * sr)
    pad_tail = int(0.45 * sr)

    total_len = pad_lead + len(turn1) + gap_1 + mid_len + gap_2 + len(turn2) + pad_tail
    t_full = np.arange(total_len, dtype=np.float32) / float(sr)

    # Subtle steady low-level ambient room tone (-46 dB)
    ambient = (
        0.0035 * np.sin(2.0 * math.pi * 120.0 * t_full)
        + rng.normal(0.0, 0.002, total_len).astype(np.float32)
    )
    ch_left = ambient.copy()
    ch_right = ambient.copy()

    # Place Operator on Left Channel
    s1_start = pad_lead
    ch_left[s1_start : s1_start + len(turn1)] += turn1
    ch_right[s1_start : s1_start + len(turn1)] += 0.06 * turn1

    # Mid-call window: swept emergency siren + metallic bearing screech on both channels
    mid_start = s1_start + len(turn1) + gap_1
    if inject_acoustic_fault:
        t_mid = np.arange(mid_len, dtype=np.float32) / float(sr)
        # Emergency two-tone / swept warning siren (800 <-> 1750 Hz) + high-frequency metallic screech harmonics
        inst_freq = 1250.0 + 480.0 * np.sin(2.0 * math.pi * 3.2 * t_mid)
        phase = 2.0 * math.pi * np.cumsum(inst_freq) / float(sr)
        siren = 0.42 * np.sin(phase) + 0.22 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase)
        piezo_gate = (np.sin(2.0 * math.pi * 7.5 * t_mid) > -0.2).astype(np.float32)
        screech = 0.18 * np.sin(2.0 * math.pi * 2950.0 * t_mid + 4.0 * np.sin(2.0 * math.pi * 23.0 * t_mid))
        env = np.minimum(1.0, np.minimum(t_mid / 0.08, (t_mid[-1] - t_mid) / 0.08))
        fault_wave = ((siren * piezo_gate) + screech) * env
        ch_left[mid_start : mid_start + mid_len] += fault_wave.astype(np.float32)
        ch_right[mid_start : mid_start + mid_len] += fault_wave.astype(np.float32)

    # Place Technician on Right Channel
    s2_start = mid_start + mid_len + gap_2
    ch_right[s2_start : s2_start + len(turn2)] += turn2
    ch_left[s2_start : s2_start + len(turn2)] += 0.06 * turn2

    stereo = np.clip(np.stack([ch_left, ch_right], axis=-1), -0.98, 0.98).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    raw_bytes = buf.getvalue()
    _WAV_FIXTURE_CACHE[cache_key] = raw_bytes
    return raw_bytes
