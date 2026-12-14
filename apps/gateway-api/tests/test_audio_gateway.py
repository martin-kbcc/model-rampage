from __future__ import annotations

import io
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import polars as pl
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.main import create_gateway_app
from rampage_contracts import (
    ArtifactStore,
    AudioIntelligenceSummary,
    AudioSegmentItem,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
)


def _build_stub_audio_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-audio",
            display_name="Whisper-v3-Turbo + LAION CLAP",
            domain="audio",
            models=["openai/whisper-large-v3-turbo", "laion/clap-htsat-unfused"],
            licenses=["MIT", "Apache-2.0"],
            accepted_extensions=[".wav", ".mp3", ".flac", ".ogg", ".m4a"],
            description="Speech & acoustic anomaly service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        assert req.input_uri.startswith("s3://") and req.input_uri.endswith(".wav")
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "segment_id": [1, 2, 3],
                "record_type": ["speech", "acoustic_event", "speech"],
                "start_s": [0.35, 5.10, 8.95],
                "end_s": [4.25, 8.10, 13.80],
                "duration_s": [3.90, 3.00, 4.85],
                "speaker": ["Speaker_1 (Ch-L)", "ACOUSTIC_SENSOR", "Speaker_2 (Ch-R)"],
                "transcript": [
                    "Line four turbine check. Pressure and temperature are nominal.",
                    "[Acoustic Fault Detected: loud emergency alarm siren or warning beep]",
                    "Warning, main bearing vibration spiked on line four. Shutting down the valve now.",
                ],
                "word_count": [9, 0, 13],
                "language": ["en", "en", "en"],
                "acoustic_label": ["Human Speech", "loud emergency alarm siren or warning beep", "Human Speech"],
                "anomaly_prob": [0.07, 0.89, 0.09],
                "is_anomalous": [False, True, False],
                "rms_db": [-14.2, -9.8, -13.6],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/audio_events.parquet")
        cv_uri = store.put_json(
            {"chart_type": "audio_intelligence", "segments": [], "acoustic_timeline": []},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=132.0,
            summary=AudioIntelligenceSummary(
                model_used="Whisper-Large-v3-Turbo + LAION CLAP",
                asr_model="openai/whisper-large-v3-turbo",
                acoustic_model="laion/clap-htsat-unfused",
                duration_s=14.2,
                sample_rate_hz=16000,
                num_channels=2,
                detected_language="en",
                num_speakers=2,
                utterance_count=2,
                word_count=22,
                anomalous_window_count=2,
                peak_anomaly_prob=0.89,
                dominant_acoustic_anomaly="loud emergency alarm siren or warning beep",
                full_transcript_preview="Speaker_1: Line four turbine check... | Speaker_2: Warning, main bearing vibration spiked...",
                events_parquet_uri=pq_uri,
                audio_wav_uri=req.input_uri,
                top_segments=[
                    AudioSegmentItem(
                        segment_id=2,
                        record_type="acoustic_event",
                        start_s=5.10,
                        end_s=8.10,
                        speaker="ACOUSTIC_SENSOR",
                        transcript="[Acoustic Fault Detected: loud emergency alarm siren or warning beep]",
                        acoustic_label="loud emergency alarm siren or warning beep",
                        anomaly_prob=0.89,
                        is_anomalous=True,
                    )
                ],
            ),
        )

    return stub


def _audio_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_audio_intelligence" not in called:
        return ModelResponse(parts=[ToolCallPart(tool_name="run_audio_intelligence", args="{}")])
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {
                            "sql_query": "SELECT speaker, start_s, end_s, transcript FROM dataset WHERE is_anomalous OR transcript ILIKE '%bearing%' ORDER BY start_s"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="Audio intelligence detected a 0.89 probability alarm fault at 5.10s–8.10s followed by Speaker_2 reporting bearing vibration at 8.95s."
            )
        ]
    )


def test_audio_wav_whisper_clap_chains_into_duckdb_transcript_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-audio": httpx.ASGITransport(app=_build_stub_audio_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_audio_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-audio")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "audio"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Transcribe this incident call with speaker separation, localize any abnormal alarm or mechanical sound, and query anomalous or bearing segments via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "0.89" in body["reply"]
    assert body["active_output_uri"].endswith("audio_events.parquet")
    print("\n[Audio WAV -> Whisper-v3-Turbo + LAION CLAP -> audio_events.parquet -> DuckDB SQL] Chain PASSED!")
