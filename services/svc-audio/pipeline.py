from __future__ import annotations

import copy
import io
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import polars as pl
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import (
    ClapModel,
    ClapProcessor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from rampage_contracts import (
    ArtifactStore,
    AudioIntelligenceSummary,
    AudioSegmentItem,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
WHISPER_MODEL_ID = "openai/whisper-large-v3-turbo"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"

BASELINE_ACOUSTIC_PROMPTS = [
    "This is a sound of a person speaking, talking, or normal human conversation",
    "This is a sound of human voice speaking over a telephone, intercom, or radio",
    "This is a sound of synthesized voiceover or clear spoken announcement",
    "This is a sound of quiet room tone, silence, or steady low background hum",
]
DEFAULT_ANOMALY_ACOUSTIC_PROMPTS = [
    "This is a sound of a loud emergency alarm siren or piercing warning buzzer",
    "This is a sound of harsh metallic grinding screech or broken machine bearing friction",
    "This is a sound of a high pressure steam pipe leak or loud compressed air hiss",
    "This is a sound of a loud crash impact bang explosion or shattering glass",
    "This is a sound of panic screaming or violent distressed yelling",
]
WHISPER_HALLUCINATION_PHRASES = {
    "thank you",
    "thank you for watching",
    "thanks for watching",
    "you",
    "[music]",
    "(music)",
    "music",
    "subtitles by the amara.org community",
}

_AUDIO_ENGINE_CACHE: dict[str, dict[str, Any]] = {}


def _clean_prompt_display(prompt: str) -> str:
    prefix = "this is a sound of "
    p = prompt.strip()
    if p.lower().startswith(prefix):
        p = p[len(prefix) :].strip()
    if p.lower().startswith("a "):
        p = p[2:].strip()
    return p


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _decode_audio_bytes(raw: bytes, ext: str) -> tuple[np.ndarray, int, list[str]]:
    warnings: list[str] = []
    try:
        audio_2d, sr = sf.read(io.BytesIO(raw), always_2d=True, dtype="float32")
        return np.nan_to_num(audio_2d, nan=0.0).astype(np.float32), int(sr), warnings
    except Exception:
        pass

    import av

    container = av.open(io.BytesIO(raw))
    audio_stream = next((s for s in container.streams if s.type == "audio"), None)
    if audio_stream is None:
        raise ValueError(f"No audio track found in '{ext}' file.")

    sr = int(audio_stream.rate or 16000)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio_stream):
        arr = frame.to_ndarray()
        if arr.ndim == 1:
            arr = arr[None, :]
        if frame.format.is_planar:
            arr_sc = arr.T
        else:
            n_ch = max(1, len(frame.layout.channels))
            arr_sc = arr.reshape(-1, n_ch)
        if np.issubdtype(arr_sc.dtype, np.integer):
            info = np.iinfo(arr_sc.dtype)
            arr_sc = arr_sc.astype(np.float32) / float(max(abs(info.min), info.max))
        else:
            arr_sc = arr_sc.astype(np.float32)
        chunks.append(arr_sc)

    container.close()
    if not chunks:
        raise ValueError("Decoded 0 audio samples from file.")
    full = np.concatenate(chunks, axis=0)
    return np.clip(np.nan_to_num(full, nan=0.0), -1.0, 1.0).astype(np.float32), sr, warnings


def _resample_1d(wave_1d: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or wave_1d.size == 0:
        return wave_1d.astype(np.float32)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(wave_1d, up, down).astype(np.float32)


def _load_audio_engines(device: str) -> dict[str, Any]:
    if device in _AUDIO_ENGINE_CACHE:
        return _AUDIO_ENGINE_CACHE[device]

    whisper_dtype = torch.float16 if device == "cuda" else torch.float32
    whisper_proc = WhisperProcessor.from_pretrained(WHISPER_MODEL_ID)
    whisper_model = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_MODEL_ID,
        torch_dtype=whisper_dtype,
    ).to(device)
    whisper_model.eval()

    clap_proc = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
    clap_model = ClapModel.from_pretrained(CLAP_MODEL_ID, use_safetensors=False).to(device)
    clap_model.eval()

    bundle = {
        "whisper_proc": whisper_proc,
        "whisper_model": whisper_model,
        "whisper_dtype": whisper_dtype,
        "clap_proc": clap_proc,
        "clap_model": clap_model,
        "device": device,
    }
    _AUDIO_ENGINE_CACHE[device] = bundle
    return bundle


def _rms_db(seg: np.ndarray) -> float:
    if seg.size == 0:
        return -80.0
    rms = float(np.sqrt(np.mean(np.square(seg.astype(np.float64))) + 1e-12))
    return round(max(-80.0, 20.0 * math.log10(max(rms, 1e-4))), 2)


def _vocal_band_energy_ratio(seg_16k: np.ndarray) -> float:
    """Fraction of spectral energy inside human fundamental/first-formant voice band (85 Hz .. 750 Hz)."""
    if seg_16k.size < 256:
        return 0.5
    win = seg_16k[: min(seg_16k.size, 32000)]
    spec = np.abs(np.fft.rfft(win * np.hanning(win.size))) ** 2
    freqs = np.fft.rfftfreq(win.size, d=1.0 / 16000.0)
    tot = float(spec.sum()) + 1e-12
    vocal = float(spec[(freqs >= 85.0) & (freqs <= 750.0)].sum())
    return vocal / tot


def _estimate_pitch_and_centroid(seg_16k: np.ndarray) -> tuple[float, float]:
    if seg_16k.size < 800:
        return 160.0, 900.0
    win = seg_16k[: min(seg_16k.size, 24000)].astype(np.float64)
    win = win - win.mean()
    spec = np.abs(np.fft.rfft(win * np.hanning(win.size)))
    freqs = np.fft.rfftfreq(win.size, d=1.0 / 16000.0)
    centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))

    corr = np.correlate(win[:4000], win[:4000], mode="full")
    corr = corr[len(corr) // 2 :]
    min_lag = int(16000 / 360)
    max_lag = min(len(corr) - 1, int(16000 / 75))
    if max_lag > min_lag:
        lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
        f0 = 16000.0 / float(max(lag, 1))
    else:
        f0 = 160.0
    return f0, centroid


def _segment_active_regions(
    mono_16k: np.ndarray,
    *,
    min_silence_s: float = 0.42,
    min_region_s: float = 0.45,
    max_region_s: float = 24.0,
) -> list[tuple[int, int]]:
    sr = 16000
    hop = int(0.025 * sr)
    if mono_16k.size < hop * 4:
        return [(0, mono_16k.size)] if mono_16k.size > 0 else []

    n_frames = mono_16k.size // hop
    framed = mono_16k[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(framed ** 2, axis=1) + 1e-12)

    noise_floor = float(np.percentile(rms, 20.0))
    peak_rms = float(np.percentile(rms, 95.0))
    thresh = max(noise_floor * 2.8, noise_floor + 0.08 * max(0.0, peak_rms - noise_floor), 0.008)

    active = rms >= thresh
    min_sil_frames = max(2, int(round(min_silence_s / 0.025)))
    min_reg_frames = max(3, int(round(min_region_s / 0.025)))
    max_reg_frames = int(round(max_region_s / 0.025))

    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < min_sil_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    regions: list[tuple[int, int]] = []
    i = 0
    pad_frames = 4
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            if (j - i) >= min_reg_frames:
                cur = i
                while (j - cur) > max_reg_frames:
                    s0 = max(0, (cur - pad_frames) * hop)
                    s1 = min(mono_16k.size, (cur + max_reg_frames) * hop)
                    regions.append((s0, s1))
                    cur += max_reg_frames
                if (j - cur) >= min_reg_frames:
                    s0 = max(0, (cur - pad_frames) * hop)
                    s1 = min(mono_16k.size, (j + pad_frames) * hop)
                    regions.append((s0, s1))
            i = j
        else:
            i += 1

    if not regions and float(rms.max()) >= 0.006:
        regions.append((0, min(mono_16k.size, max_reg_frames * hop)))
    return regions


def _score_clap_windows(
    engines: dict[str, Any],
    mono_48k: np.ndarray,
    anomaly_prompts: list[str],
    anomaly_threshold: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    Evaluates LAION CLAP across sliding 2.5s windows (1.25s hop) at 48 kHz using
    prompt-count-invariant Champion-vs-Champion L2-normalized cosine similarity:
      `anomaly_prob = sigmoid(12.0 * (max_anom_cos - max_normal_cos - 0.04))`
    """
    sr48 = 48000
    win_samples = int(2.5 * sr48)
    hop_samples = int(1.25 * sr48)

    starts: list[int] = []
    if mono_48k.size <= win_samples:
        starts = [0]
    else:
        pos = 0
        while pos + int(0.6 * sr48) < mono_48k.size:
            starts.append(pos)
            if pos + win_samples >= mono_48k.size:
                break
            pos += hop_samples

    windows_list: list[np.ndarray] = []
    bounds: list[tuple[float, float, float]] = []
    for s0 in starts:
        s1 = min(mono_48k.size, s0 + win_samples)
        chunk = mono_48k[s0:s1]
        db_val = _rms_db(chunk)
        if chunk.size < win_samples:
            chunk = np.pad(chunk, (0, win_samples - chunk.size))
        windows_list.append(chunk.astype(np.float32))
        bounds.append((round(s0 / float(sr48), 2), round(s1 / float(sr48), 2), db_val))

    formatted_anom = [
        p if p.lower().startswith("this is a sound of") else f"This is a sound of {p}"
        for p in anomaly_prompts
    ]
    all_prompts = BASELINE_ACOUSTIC_PROMPTS + formatted_anom
    n_base = len(BASELINE_ACOUSTIC_PROMPTS)

    clap_proc = engines["clap_proc"]
    clap_model = engines["clap_model"]
    device = engines["device"]

    text_inputs = clap_proc.tokenizer(all_prompts, padding=True, truncation=True, return_tensors="pt")
    audio_inputs = clap_proc.feature_extractor(windows_list, sampling_rate=sr48, return_tensors="pt")

    merged_inputs: dict[str, Any] = {}
    for k, v in {**text_inputs, **audio_inputs}.items():
        merged_inputs[k] = v.to(device) if hasattr(v, "to") else v

    with torch.no_grad():
        out = clap_model(**merged_inputs)
        a_emb = F.normalize(out.audio_embeds.float(), dim=-1)
        t_emb = F.normalize(out.text_embeds.float(), dim=-1)
        cos_sim = (a_emb @ t_emb.T).detach().cpu().numpy()

    timeline: list[dict[str, Any]] = []
    for idx, (t0, t1, db_val) in enumerate(bounds):
        sims = cos_sim[idx]
        norm_sims = sims[:n_base]
        anom_sims = sims[n_base:]

        best_norm_cos = float(np.max(norm_sims))
        best_speech_cos = float(np.max(norm_sims[:3]))
        best_anom_idx = int(np.argmax(anom_sims))
        best_anom_cos = float(anom_sims[best_anom_idx])
        best_anom_label = _clean_prompt_display(anomaly_prompts[best_anom_idx])

        silence_gate = 0.0 if db_val < -43.0 else (0.45 if db_val < -38.0 else 1.0)
        raw_prob = (1.0 / (1.0 + math.exp(-12.0 * (best_anom_cos - best_norm_cos - 0.045)))) * silence_gate
        speech_prob = (1.0 / (1.0 + math.exp(-10.0 * (best_speech_cos - max(float(norm_sims[3]), best_anom_cos))))) * silence_gate

        is_anom = bool(raw_prob >= anomaly_threshold)
        top_label = best_anom_label if is_anom else (
            "Human Speech" if best_speech_cos >= float(norm_sims[3]) and db_val >= -38.0 else "Normal Ambient / Hum"
        )
        timeline.append(
            {
                "window_idx": idx + 1,
                "start_s": t0,
                "end_s": t1,
                "mid_s": round(0.5 * (t0 + t1), 2),
                "anomaly_prob": round(raw_prob, 4),
                "speech_prob": round(speech_prob, 4),
                "top_anomaly_candidate": best_anom_label,
                "display_label": top_label,
                "is_anomalous": is_anom,
                "rms_db": db_val,
            }
        )
    return timeline, cos_sim


def _assign_speakers(
    speech_turns: list[dict[str, Any]],
    audio_2d: np.ndarray,
    orig_sr: int,
    mono_16k: np.ndarray,
    max_speakers: int = 3,
) -> list[str]:
    if not speech_turns:
        return []
    n_ch = audio_2d.shape[1]
    if n_ch >= 2:
        energies: list[tuple[float, float]] = []
        distinct_channels = set()
        for t in speech_turns:
            i0 = max(0, int(t["start_s"] * orig_sr))
            i1 = min(audio_2d.shape[0], int(t["end_s"] * orig_sr))
            e_l = float(np.sqrt(np.mean(audio_2d[i0:i1, 0] ** 2) + 1e-12))
            e_r = float(np.sqrt(np.mean(audio_2d[i0:i1, 1] ** 2) + 1e-12))
            energies.append((e_l, e_r))
            if e_l >= e_r * 1.5:
                distinct_channels.add("L")
            elif e_r >= e_l * 1.5:
                distinct_channels.add("R")
        if len(distinct_channels) >= 2:
            return [
                "Speaker_1 (Ch-L)" if e_l >= e_r else "Speaker_2 (Ch-R)"
                for e_l, e_r in energies
            ]

    if len(speech_turns) == 1:
        return ["Speaker_1"]

    feats: list[np.ndarray] = []
    for t in speech_turns:
        s0 = max(0, int(t["start_s"] * 16000))
        s1 = min(mono_16k.size, int(t["end_s"] * 16000))
        f0, cent = _estimate_pitch_and_centroid(mono_16k[s0:s1])
        feats.append(np.array([math.log(max(f0, 60.0)), math.log(max(cent, 200.0))], dtype=np.float64))

    prototypes: list[np.ndarray] = [feats[0]]
    labels: list[str] = ["Speaker_1"]
    dist_thresh = 0.085

    for vec in feats[1:]:
        dists = [float(np.linalg.norm(vec - p)) for p in prototypes]
        best_i = int(np.argmin(dists))
        if dists[best_i] > dist_thresh and len(prototypes) < max_speakers:
            prototypes.append(vec)
            labels.append(f"Speaker_{len(prototypes)}")
        else:
            prototypes[best_i] = 0.7 * prototypes[best_i] + 0.3 * vec
            labels.append(f"Speaker_{best_i + 1}")
    return labels


def _detect_whisper_lang_code(whisper_proc: Any, pred_ids: torch.Tensor) -> str:
    if pred_ids.numel() == 0:
        return "en"
    toks = whisper_proc.tokenizer.convert_ids_to_tokens(pred_ids[0, :6].tolist())
    for tk in toks:
        if isinstance(tk, str) and tk.startswith("<|") and tk.endswith("|>") and len(tk) in (6, 7):
            code = tk[2:-2]
            if code.isalpha() and code not in {"transcribe", "translate", "notimestamps"}:
                return code
    return "en"


def validate_audio_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_AUDIO_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected one of {sorted(SUPPORTED_EXTENSIONS)}.",
                )
            ],
        )
    try:
        raw = store.download_bytes(req.input_uri)
        audio_2d, sr, warnings = _decode_audio_bytes(raw, ext)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="AUDIO_DECODE_ERROR", message=str(exc))],
        )

    dur_s = round(audio_2d.shape[0] / float(max(sr, 1)), 2)
    return ValidateResponse(
        valid=True,
        inferred_schema={
            "duration_s": str(dur_s),
            "sample_rate_hz": str(sr),
            "channels": str(audio_2d.shape[1]),
        },
        row_count=max(1, int(round(dur_s))),
        issues=[ValidationIssue(severity="warning", code="AUDIO_NOTE", message=w) for w in warnings],
    )


def run_audio_intelligence(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        ext = _ext_from_uri(req.input_uri)
        raw = store.download_bytes(req.input_uri)
        audio_2d, orig_sr, warnings = _decode_audio_bytes(raw, ext)

        n_samples, n_channels = audio_2d.shape
        duration_s = round(n_samples / float(max(orig_sr, 1)), 2)
        mono_orig = audio_2d.mean(axis=1).astype(np.float32)

        mono_16k = _resample_1d(mono_orig, orig_sr, 16000)
        mono_48k = _resample_1d(mono_orig, orig_sr, 48000)

        anomaly_threshold = float(
            req.parameters.get("anomaly_threshold")
            if req.parameters.get("anomaly_threshold") is not None
            else 0.55
        )
        custom_prompts = req.parameters.get("acoustic_prompts")
        anomaly_prompts = (
            [str(p).strip() for p in custom_prompts if str(p).strip()]
            if isinstance(custom_prompts, list) and custom_prompts
            else list(DEFAULT_ANOMALY_ACOUSTIC_PROMPTS)
        )
        req_language = req.parameters.get("language")

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"
        engines = _load_audio_engines(device)

        # 1. Sliding-window Zero-Shot Acoustic Anomaly Scoring via LAION CLAP
        timeline, _ = _score_clap_windows(engines, mono_48k, anomaly_prompts, anomaly_threshold)

        # 2. Activity Segmentation + Whisper-Large-v3-Turbo Multilingual Transcription
        regions = _segment_active_regions(mono_16k)
        whisper_proc = engines["whisper_proc"]
        whisper_model = engines["whisper_model"]
        w_dtype = engines["whisper_dtype"]

        base_gen_cfg = copy.deepcopy(whisper_model.generation_config)
        base_gen_cfg.forced_decoder_ids = None
        base_gen_cfg.max_length = None
        base_gen_cfg.max_new_tokens = 128
        base_gen_cfg.task = "transcribe"
        if req_language:
            base_gen_cfg.language = str(req_language)

        speech_turns: list[dict[str, Any]] = []
        acoustic_only_events: list[dict[str, Any]] = []
        detected_lang = str(req_language or "en")
        got_lang = bool(req_language)

        for s0, s1 in regions:
            t_start = round(s0 / 16000.0, 2)
            t_end = round(s1 / 16000.0, 2)
            seg_wave = mono_16k[s0:s1]
            seg_db = _rms_db(seg_wave)
            vocal_ratio = _vocal_band_energy_ratio(seg_wave)

            overlapping_win = [
                w for w in timeline if not (w["end_s"] <= t_start or w["start_s"] >= t_end)
            ]
            max_win_anom = max((float(w["anomaly_prob"]) for w in overlapping_win), default=0.0)
            top_anom_lbl = (
                max(overlapping_win, key=lambda w: w["anomaly_prob"])["top_anomaly_candidate"]
                if overlapping_win
                else _clean_prompt_display(anomaly_prompts[0])
            )

            # High-frequency non-vocal alarm/screech burst -> log directly as acoustic_event
            if vocal_ratio < 0.14 and max_win_anom >= anomaly_threshold:
                acoustic_only_events.append(
                    {
                        "record_type": "acoustic_event",
                        "start_s": t_start,
                        "end_s": t_end,
                        "speaker": "ACOUSTIC_SENSOR",
                        "transcript": f"[Acoustic Fault Detected: {top_anom_lbl}]",
                        "acoustic_label": top_anom_lbl,
                        "anomaly_prob": round(max_win_anom, 4),
                        "is_anomalous": True,
                        "rms_db": seg_db,
                    }
                )
                continue

            w_inputs = whisper_proc(
                seg_wave,
                sampling_rate=16000,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            in_feats = w_inputs.input_features.to(device=device, dtype=w_dtype)
            gen_kwargs: dict[str, Any] = {"generation_config": base_gen_cfg}
            if "attention_mask" in w_inputs:
                gen_kwargs["attention_mask"] = w_inputs.attention_mask.to(device)

            with torch.no_grad():
                pred_ids = whisper_model.generate(in_feats, **gen_kwargs)

            if not got_lang:
                detected_lang = _detect_whisper_lang_code(whisper_proc, pred_ids)
                got_lang = True

            text = whisper_proc.batch_decode(
                pred_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            alnum_count = sum(1 for ch in text if ch.isalnum())
            norm_phrase = text.lower().strip(".!,? ")
            is_non_speech_token = (
                alnum_count < 3
                or (norm_phrase in WHISPER_HALLUCINATION_PHRASES and (seg_db < -30.0 or max_win_anom >= anomaly_threshold))
            )

            if is_non_speech_token:
                if max_win_anom >= anomaly_threshold:
                    acoustic_only_events.append(
                        {
                            "record_type": "acoustic_event",
                            "start_s": t_start,
                            "end_s": t_end,
                            "speaker": "ACOUSTIC_SENSOR",
                            "transcript": f"[Acoustic Fault Detected: {top_anom_lbl}]",
                            "acoustic_label": top_anom_lbl,
                            "anomaly_prob": round(max_win_anom, 4),
                            "is_anomalous": True,
                            "rms_db": seg_db,
                        }
                    )
                continue

            speech_turns.append(
                {
                    "record_type": "speech",
                    "start_s": t_start,
                    "end_s": t_end,
                    "transcript": text,
                    "acoustic_label": top_anom_lbl if max_win_anom >= anomaly_threshold else "Human Speech",
                    "anomaly_prob": round(max_win_anom, 4),
                    "is_anomalous": bool(max_win_anom >= anomaly_threshold),
                    "rms_db": seg_db,
                }
            )

        # 3. Speaker Diarization Assignment (only over real spoken dialogue turns)
        speaker_labels = _assign_speakers(speech_turns, audio_2d, orig_sr, mono_16k)
        for turn, spk in zip(speech_turns, speaker_labels):
            turn["speaker"] = spk

        combined_events = list(speech_turns) + list(acoustic_only_events)
        for w in timeline:
            if w["is_anomalous"]:
                already_covered = any(
                    not (ev["end_s"] <= w["start_s"] or ev["start_s"] >= w["end_s"]) and ev["is_anomalous"]
                    for ev in combined_events
                )
                if not already_covered:
                    combined_events.append(
                        {
                            "record_type": "acoustic_event",
                            "start_s": w["start_s"],
                            "end_s": w["end_s"],
                            "speaker": "ACOUSTIC_SENSOR",
                            "transcript": f"[Acoustic Fault Detected: {w['top_anomaly_candidate']}]",
                            "acoustic_label": w["top_anomaly_candidate"],
                            "anomaly_prob": w["anomaly_prob"],
                            "is_anomalous": True,
                            "rms_db": w["rms_db"],
                        }
                    )

        combined_events.sort(key=lambda e: (e["start_s"], e["end_s"]))

        # 4. Upload browser-playable WAV + unified `audio_events.parquet`
        prefix = req.output_prefix.strip("/")
        wav_buf = io.BytesIO()
        play_sr = 16000
        if n_channels >= 2:
            ch0 = _resample_1d(audio_2d[:, 0], orig_sr, play_sr)
            ch1 = _resample_1d(audio_2d[:, 1], orig_sr, play_sr)
            min_n = min(len(ch0), len(ch1))
            sf.write(wav_buf, np.stack([ch0[:min_n], ch1[:min_n]], axis=-1), play_sr, format="WAV", subtype="PCM_16")
        else:
            sf.write(wav_buf, mono_16k, play_sr, format="WAV", subtype="PCM_16")
        wav_uri = store.upload_bytes(wav_buf.getvalue(), f"{prefix}/playback_audio.wav", content_type="audio/wav")

        parquet_rows: list[dict[str, Any]] = []
        segment_models: list[AudioSegmentItem] = []
        speaker_seconds: dict[str, float] = {}

        for idx, ev in enumerate(combined_events, start=1):
            dur = round(max(0.05, float(ev["end_s"]) - float(ev["start_s"])), 2)
            txt = str(ev["transcript"])
            wc = len(txt.split()) if ev["record_type"] == "speech" else 0
            if ev["record_type"] == "speech":
                speaker_seconds[ev["speaker"]] = round(speaker_seconds.get(ev["speaker"], 0.0) + dur, 2)

            parquet_rows.append(
                {
                    "segment_id": idx,
                    "record_type": ev["record_type"],
                    "start_s": float(ev["start_s"]),
                    "end_s": float(ev["end_s"]),
                    "duration_s": dur,
                    "speaker": str(ev["speaker"]),
                    "transcript": txt,
                    "word_count": wc,
                    "language": detected_lang,
                    "acoustic_label": str(ev["acoustic_label"]),
                    "anomaly_prob": float(ev["anomaly_prob"]),
                    "is_anomalous": bool(ev["is_anomalous"]),
                    "rms_db": float(ev["rms_db"]),
                }
            )
            segment_models.append(
                AudioSegmentItem(
                    segment_id=idx,
                    record_type=ev["record_type"],
                    start_s=float(ev["start_s"]),
                    end_s=float(ev["end_s"]),
                    speaker=str(ev["speaker"]),
                    transcript=txt,
                    acoustic_label=str(ev["acoustic_label"]),
                    anomaly_prob=float(ev["anomaly_prob"]),
                    is_anomalous=bool(ev["is_anomalous"]),
                )
            )

        if not parquet_rows:
            parquet_rows.append(
                {
                    "segment_id": 1,
                    "record_type": "acoustic_event",
                    "start_s": 0.0,
                    "end_s": duration_s,
                    "duration_s": duration_s,
                    "speaker": "NONE",
                    "transcript": "",
                    "word_count": 0,
                    "language": detected_lang,
                    "acoustic_label": "Quiet / Ambient",
                    "anomaly_prob": float(max((w["anomaly_prob"] for w in timeline), default=0.0)),
                    "is_anomalous": False,
                    "rms_db": _rms_db(mono_16k),
                }
            )

        pq_df = pl.DataFrame(parquet_rows)
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/audio_events.parquet",
            content_type="application/octet-stream",
        )

        n_bins = min(180, max(24, mono_16k.size // 400))
        trimmed = mono_16k[: (mono_16k.size // n_bins) * n_bins].reshape(n_bins, -1)
        waveform_peaks = [
            {
                "time_s": round((i + 0.5) * duration_s / float(n_bins), 2),
                "amplitude": round(float(np.max(np.abs(trimmed[i]))), 4),
            }
            for i in range(n_bins)
        ]

        anom_windows = [w for w in timeline if w["is_anomalous"]]
        peak_win = max(timeline, key=lambda w: w["anomaly_prob"]) if timeline else None
        peak_prob = round(float(peak_win["anomaly_prob"]), 4) if peak_win else 0.0
        dom_anom = (
            str(peak_win["top_anomaly_candidate"])
            if (peak_win and peak_prob >= anomaly_threshold)
            else "Nominal (No Acoustic Fault)"
        )

        unique_speakers = sorted({t["speaker"] for t in speech_turns})
        total_words = sum(len(t["transcript"].split()) for t in speech_turns)
        preview_lines = [f"{t['speaker']}: {t['transcript']}" for t in speech_turns]
        transcript_preview = " | ".join(preview_lines)[:320] if preview_lines else "(No spoken dialogue)"

        model_label = "Whisper-Large-v3-Turbo + LAION CLAP"
        canvas_uri = store.put_json(
            {
                "chart_type": "audio_intelligence",
                "model_used": model_label,
                "asr_model": WHISPER_MODEL_ID,
                "acoustic_model": CLAP_MODEL_ID,
                "duration_s": duration_s,
                "sample_rate_hz": orig_sr,
                "num_channels": n_channels,
                "detected_language": detected_lang,
                "num_speakers": len(unique_speakers),
                "speaker_seconds": speaker_seconds,
                "utterance_count": len(speech_turns),
                "word_count": total_words,
                "anomaly_threshold": anomaly_threshold,
                "anomalous_window_count": len(anom_windows),
                "peak_anomaly_prob": peak_prob,
                "dominant_acoustic_anomaly": dom_anom,
                "audio_wav_uri": wav_uri,
                "events_parquet_uri": pq_uri,
                "waveform_peaks": waveform_peaks,
                "acoustic_timeline": timeline,
                "segments": [s.model_dump() for s in segment_models],
            },
            f"{prefix}/canvas.json",
        )

        summary = AudioIntelligenceSummary(
            model_used=model_label,
            asr_model=WHISPER_MODEL_ID,
            acoustic_model=CLAP_MODEL_ID,
            duration_s=duration_s,
            sample_rate_hz=orig_sr,
            num_channels=n_channels,
            detected_language=detected_lang,
            num_speakers=len(unique_speakers),
            utterance_count=len(speech_turns),
            word_count=total_words,
            anomalous_window_count=len(anom_windows),
            peak_anomaly_prob=peak_prob,
            dominant_acoustic_anomaly=dom_anom,
            full_transcript_preview=transcript_preview,
            events_parquet_uri=pq_uri,
            audio_wav_uri=wav_uri,
            top_segments=segment_models[:16],
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=canvas_uri,
            execution_time_ms=elapsed_ms,
            summary=summary,
            warnings=warnings,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="failed",
            execution_time_ms=elapsed_ms,
            error_message=f"{type(exc).__name__}: {exc}",
        )
