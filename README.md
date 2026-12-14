# Model Rampage (Open-Source Workstation Edition)

**Model Rampage** is a 100% open-source, air-gap-ready multimodal AI & optimization workbench combining **15 purpose-built vertical foundation engines (`:3001`–`:3015`)** behind a unified Concierge Gateway (`:8080`), DuckDB SQL layer, LRU GPU VRAM Manager, and interactive Next.js Split-Pane Studio (`:3000`).

## 15 Integrated Vertical Engines (`Apache-2.0` / `MIT`)
- **`:3001` Forecasting:** `Chronos-3` probabilistic time-series forecasting
- **`:3002` Tabular Zero-Shot ML:** `TabICLv2` in-context tabular classification & regression
- **`:3003` Document Intelligence:** `IBM Docling` PDF/DOCX layout & table-to-Parquet extraction
- **`:3004` Visual Defect Inspection:** `Anomalib` zero-shot industrial surface anomaly heatmaps
- **`:3005` Open-Vocabulary Segmentation:** `Grounded SAM 2.1` pixel metrology & counting
- **`:3006` Metric 3D Reconstruction:** `Microsoft MoGe-2` single-photo 3D point-cloud metrology
- **`:3007` Multivariate Sensor Telemetry:** `Datadog Toto` multi-sensor anomaly detection
- **`:3008` Multi-Table Relational ML:** `RelICL` relational Snowflake/star-schema predictions
- **`:3009` Multispectral Earth Observation:** `NASA/IBM Prithvi-EO-2.0` 16-bit HLS GeoTIFF analytics
- **`:3010` Audio & Acoustic Faults:** `Whisper-Large-v3-Turbo` + `LAION CLAP`
- **`:3011` Multi-Frame Video Metrology:** `SAM 2.1 + Grounding DINO + ByteTrack`
- **`:3012` Prescriptive MILP Optimization:** `HiGHS` exact budget & inventory optimization
- **`:3013` Causal Uplift & Promo ROI:** `CausalPFN` de-confounded CATE/ATE ("Persuadables vs. Sure Things")
- **`:3014` Private Citation RAG:** Hybrid `Okapi BM25` + `Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`
- **`:3015` Private Software & Data Engineering Studio:** 4-bit `Qwen3-Coder-30B-A3B-Instruct` + `pytest` sandbox

## Local Quickstart (Ubuntu + NVIDIA GPUs)
```bash
./scripts/app-up.sh
# Open http://localhost:3000
```

## License
Apache-2.0 (`LICENSE`).
