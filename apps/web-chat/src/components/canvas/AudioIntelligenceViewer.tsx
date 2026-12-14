"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  AlertTriangle,
  Download,
  Mic,
  Play,
  Search,
  SlidersHorizontal,
  Users,
  Volume2,
} from "lucide-react";
import {
  AudioIntelligenceCanvasPayload,
  getCsvDownloadUrl,
  getRawArtifactUrl,
} from "@/lib/api";

export function AudioIntelligenceViewer({
  payload,
  outputUri,
}: {
  payload: AudioIntelligenceCanvasPayload;
  outputUri?: string | null;
}) {
  const [liveThreshold, setLiveThreshold] = useState<number>(payload.anomaly_threshold ?? 0.55);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [currentTimeS, setCurrentTimeS] = useState<number>(0);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const timelineChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveThreshold(payload.anomaly_threshold ?? 0.55);
    setCurrentTimeS(0);
  }, [payload.audio_wav_uri, payload.anomaly_threshold]);

  const seekAndPlay = (timeS: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, timeS);
    el.play().catch(() => {});
  };

  const liveAnomWindows = useMemo(
    () => (payload.acoustic_timeline || []).filter((w) => w.anomaly_prob >= liveThreshold),
    [payload.acoustic_timeline, liveThreshold],
  );

  const filteredSegments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return (payload.segments || []).filter((seg) => {
      if (!q) return true;
      return (
        seg.transcript.toLowerCase().includes(q) ||
        seg.speaker.toLowerCase().includes(q) ||
        seg.acoustic_label.toLowerCase().includes(q)
      );
    });
  }, [payload.segments, searchQuery]);

  useEffect(() => {
    if (!timelineChartRef.current || !payload.acoustic_timeline?.length) return;
    const chart = echarts.init(timelineChartRef.current);

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
        formatter: (params: any) => {
          const idx = params?.[0]?.dataIndex ?? 0;
          const win = payload.acoustic_timeline[idx];
          if (!win) return "";
          return (
            `<div style="font-family:monospace">` +
            `<strong>${win.start_s.toFixed(1)}s – ${win.end_s.toFixed(1)}s</strong><br/>` +
            `Fault Prob: <strong>${(win.anomaly_prob * 100).toFixed(1)}%</strong><br/>` +
            `Sound: ${win.display_label}<br/>` +
            `Level: ${win.rms_db} dB (click to play)` +
            `</div>`
          );
        },
      },
      legend: {
        top: 0,
        textStyle: { color: "#cbd5e1", fontSize: 10 },
        data: ["Acoustic Fault Probability (%)", "Speech Presence (%)"],
      },
      grid: { left: 44, right: 16, top: 28, bottom: 26 },
      xAxis: {
        type: "category",
        data: payload.acoustic_timeline.map((w) => `${w.mid_s.toFixed(1)}s`),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Acoustic Fault Probability (%)",
          type: "line",
          smooth: 0.25,
          lineStyle: { width: 2.5, color: "#f43f5e" },
          itemStyle: { color: "#f43f5e" },
          areaStyle: { color: "rgba(244, 63, 94, 0.18)" },
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: "#f59e0b", type: "dashed", width: 1.5 },
            data: [{ yAxis: Number((liveThreshold * 100).toFixed(1)) }],
          },
          data: payload.acoustic_timeline.map((w) => Number((w.anomaly_prob * 100).toFixed(1))),
        },
        {
          name: "Speech Presence (%)",
          type: "bar",
          barMaxWidth: 14,
          itemStyle: { color: "rgba(56, 189, 248, 0.35)", borderRadius: [3, 3, 0, 0] },
          data: payload.acoustic_timeline.map((w) => Number((w.speech_prob * 100).toFixed(1))),
        },
      ],
    });

    chart.on("click", (params: any) => {
      const win = payload.acoustic_timeline[params?.dataIndex ?? 0];
      if (win) seekAndPlay(win.start_s);
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(timelineChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.acoustic_timeline, liveThreshold]);

  const audioUrl = getRawArtifactUrl(payload.audio_wav_uri);
  const csvUri = outputUri || payload.events_parquet_uri;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
            <Volume2 className="h-4 w-4" />
            Call Diarization &amp; Equipment Sound Intelligence ({payload.duration_s}s ·{" "}
            {payload.num_channels}ch · {payload.detected_language.toUpperCase()})
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 font-mono text-xs font-semibold text-cyan-300 ring-1 ring-cyan-500/40">
              {payload.num_speakers} SPEAKER(S) · {payload.word_count} WORDS
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {csvUri && (
            <a
              href={getCsvDownloadUrl(csvUri)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
            >
              <Download className="h-3.5 w-3.5" />
              Transcript &amp; Events CSV
            </a>
          )}
        </div>
      </div>

      {/* Synchronized HTML5 Audio Player */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
        <div className="mb-2 flex items-center justify-between text-xs text-slate-300">
          <span className="font-medium">
            Interactive Playback — Click any transcript line or red anomaly spike below to jump directly to that moment
          </span>
          <span className="font-mono text-cyan-300">
            {currentTimeS.toFixed(1)}s / {payload.duration_s}s
          </span>
        </div>
        <audio
          ref={audioRef}
          controls
          src={audioUrl}
          onTimeUpdate={(e) => setCurrentTimeS(e.currentTarget.currentTime)}
          className="h-9 w-full"
        />
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Users className="h-3.5 w-3.5 text-cyan-400" />
            Speakers &amp; Spoken Turns
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            {payload.num_speakers} Speakers · {payload.utterance_count} Turns
          </div>
          <div className="truncate text-[11px] text-slate-500">
            {Object.entries(payload.speaker_seconds || {})
              .map(([k, v]) => `${k}: ${v}s`)
              .join(" · ") || "Language: " + payload.detected_language.toUpperCase()}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
            Peak Acoustic Fault Score
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-rose-400">
            {(payload.peak_anomaly_prob * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-500">
            {liveAnomWindows.length} window(s) ≥ {(liveThreshold * 100).toFixed(0)}% cutoff
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Mic className="h-3.5 w-3.5 text-amber-400" />
            Dominant Sound Signature
          </div>
          <div className="mt-1 truncate text-sm font-bold text-amber-300">
            {payload.dominant_acoustic_anomaly}
          </div>
          <div className="text-[11px] text-slate-500">Zero-shot acoustic classification</div>
        </div>
      </div>

      {/* Acoustic Anomaly Timeline Chart + Threshold Slider */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-200">
            Acoustic Fault Timeline vs. Speech Presence (Click Chart to Seek Audio)
          </span>
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-3.5 w-3.5 text-amber-400" />
            <span className="text-slate-400">Alert Cutoff:</span>
            <input
              type="range"
              min={0.2}
              max={0.95}
              step={0.05}
              value={liveThreshold}
              onChange={(e) => setLiveThreshold(Number(e.target.value))}
              className="h-1.5 w-28 cursor-pointer accent-amber-400"
            />
            <span className="w-10 font-mono font-semibold text-amber-300">
              {(liveThreshold * 100).toFixed(0)}%
            </span>
          </div>
        </div>
        <div ref={timelineChartRef} className="h-44 w-full" />
      </div>

      {/* Searchable Diarized Transcript & Acoustic Event Stream */}
      <div className="flex flex-col gap-2.5 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-slate-200">
            Timestamped Speaker Transcript &amp; Sound Alerts
          </span>
          <div className="relative w-64">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search words, speaker, or sound..."
              className="w-full rounded-lg border border-slate-800 bg-slate-950 py-1.5 pl-8 pr-2 text-xs text-slate-100"
            />
          </div>
        </div>

        <div className="space-y-2">
          {filteredSegments.map((seg) => {
            const isPlayingNow = currentTimeS >= seg.start_s && currentTimeS <= seg.end_s;
            const isFault = seg.record_type === "acoustic_event" || seg.anomaly_prob >= liveThreshold;
            const isSpk2 = seg.speaker.includes("Speaker_2");

            return (
              <div
                key={seg.segment_id}
                onClick={() => seekAndPlay(seg.start_s)}
                className={`cursor-pointer rounded-xl border p-3 transition ${
                  isPlayingNow
                    ? "border-cyan-400 bg-cyan-950/30"
                    : isFault
                      ? "border-rose-500/60 bg-rose-950/20 hover:border-rose-400"
                      : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-mono text-[11px]">
                    <span className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-slate-200">
                      <Play className="h-2.5 w-2.5 fill-current text-cyan-400" />
                      {seg.start_s.toFixed(2)}s – {seg.end_s.toFixed(2)}s
                    </span>
                    <span
                      className={`rounded px-2 py-0.5 font-semibold ${
                        seg.record_type === "acoustic_event"
                          ? "bg-rose-500/20 text-rose-300"
                          : isSpk2
                            ? "bg-violet-500/20 text-violet-300"
                            : "bg-emerald-500/20 text-emerald-300"
                      }`}
                    >
                      {seg.speaker}
                    </span>
                  </div>

                  {isFault && (
                    <span className="rounded-full bg-rose-500/20 px-2.5 py-0.5 font-mono text-[10px] font-bold text-rose-300">
                      SOUND ALERT {(seg.anomaly_prob * 100).toFixed(0)}% · {seg.acoustic_label}
                    </span>
                  )}
                </div>

                <p className="mt-1.5 text-xs leading-relaxed text-slate-100">{seg.transcript}</p>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
