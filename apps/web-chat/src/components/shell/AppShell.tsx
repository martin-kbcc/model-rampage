"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Cloud,
  Compass,
  Cpu,
  Database,
  GitBranch,
  HardDrive,
  Layers,
  MessageSquare,
  Zap,
} from "lucide-react";
import {
  ClusterVramSnapshot,
  StorageBackendInfo,
  fetchClusterVram,
  fetchStorageInfo,
} from "@/lib/api";

const NAV_ITEMS = [
  {
    href: "/",
    label: "Solutions & Guide",
    sub: "What You Can Solve",
    icon: Compass,
    badge: "START",
  },
  {
    href: "/workbench",
    label: "Workbench",
    sub: "Ask & Analyze Files",
    icon: MessageSquare,
    badge: "LIVE",
  },
  {
    href: "/datasets",
    label: "My Data",
    sub: "Files & Business Rules",
    icon: Database,
    badge: "LIVE",
  },
  {
    href: "/jobs",
    label: "Bulk Processing",
    sub: "Folder & ZIP Batches",
    icon: Layers,
    badge: "LIVE",
  },
  {
    href: "/models",
    label: "Saved Predictors",
    sub: "Reusable Models",
    icon: Cpu,
    badge: "LIVE",
  },
  {
    href: "/pipelines",
    label: "Automations",
    sub: "Schedules & APIs",
    icon: GitBranch,
    badge: "LIVE",
  },
];

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** idx).toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [storage, setStorage] = useState<StorageBackendInfo | null>(null);
  const [vram, setVram] = useState<ClusterVramSnapshot | null>(null);

  useEffect(() => {
    let mounted = true;
    const load = () => {
      fetchStorageInfo()
        .then((info) => {
          if (mounted) setStorage(info);
        })
        .catch(() => {});
      fetchClusterVram()
        .then((snap) => {
          if (mounted) setVram(snap);
        })
        .catch(() => {});
    };
    load();
    const timer = setInterval(load, 6000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [pathname]);

  const onlineCount = vram ? vram.services.filter((s) => s.online).length : 15;

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-950 text-slate-100">
      <aside className="flex w-60 shrink-0 flex-col justify-between border-r border-slate-800/90 bg-slate-950 px-2.5 py-3">
        <div className="flex flex-col gap-4">
          {/* Brand Header */}
          <Link href="/" className="flex items-center gap-2.5 px-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500 to-cyan-500 text-slate-950 shadow-lg">
              <Zap className="h-4 w-4 fill-current" />
            </div>
            <div className="min-w-0">
              <div className="truncate text-sm font-bold tracking-tight text-white">
                Model Rampage
              </div>
              <div className="text-[10px] font-medium text-emerald-400">
                Business AI Workspace
              </div>
            </div>
          </Link>

          {/* De-Jargoned Commercial Navigation Rail */}
          <nav className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active =
                item.href === "/"
                  ? pathname === "/"
                  : pathname === item.href || pathname.startsWith(`${item.href}/`);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`group flex items-center justify-between rounded-xl px-2.5 py-2 transition ${
                    active
                      ? "bg-emerald-500/15 text-emerald-200 ring-1 ring-emerald-500/40"
                      : "text-slate-400 hover:bg-slate-900 hover:text-slate-100"
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <Icon
                      className={`h-4 w-4 shrink-0 ${
                        active ? "text-emerald-400" : "text-slate-400 group-hover:text-slate-200"
                      }`}
                    />
                    <div>
                      <div className="text-xs font-semibold leading-tight">{item.label}</div>
                      <div className="text-[10px] text-slate-500">{item.sub}</div>
                    </div>
                  </div>
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                      item.badge === "START"
                        ? "bg-cyan-500/20 text-cyan-300"
                        : item.badge === "LIVE"
                          ? "bg-emerald-500/20 text-emerald-300"
                          : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {item.badge}
                  </span>
                </Link>
              );
            })}
          </nav>
        </div>

        {/* Clean System Readiness & Private Data Vault Footer */}
        <div className="space-y-2">
          <Link
            href="/models"
            className="block rounded-xl border border-slate-800 bg-slate-900/70 p-2.5 text-[10px] transition hover:border-cyan-500/50"
          >
            <div className="mb-1.5 flex items-center justify-between font-semibold text-slate-200">
              <span className="flex items-center gap-1.5">
                <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                AI Engines Ready
              </span>
              <span className="font-mono text-emerald-400">{onlineCount}/15 Online</span>
            </div>
            {vram && vram.gpus.length > 0 && (
              <div className="space-y-1">
                {vram.gpus.map((g) => (
                  <div key={g.gpu_index} className="flex items-center gap-2">
                    <span className="w-11 font-mono text-[9px] text-slate-400">
                      Unit {g.gpu_index + 1}
                    </span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                      <div
                        style={{ width: `${Math.min(100, g.used_pct)}%` }}
                        className={`h-full ${
                          g.gpu_index === 0 ? "bg-violet-500" : "bg-emerald-400"
                        }`}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Link>

          <Link
            href="/datasets"
            className="block rounded-xl border border-slate-800 bg-slate-900/70 p-2.5 text-[11px] transition hover:border-slate-700"
          >
            <div className="flex items-center gap-1.5 font-medium text-slate-200">
              {storage?.provider_id === "cloudflare_r2" ? (
                <Cloud className="h-3.5 w-3.5 text-amber-400" />
              ) : (
                <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
              )}
              <span className="truncate">Private Data Vault</span>
            </div>
            <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-400">
              <span>{storage ? `${storage.dataset_count} saved files` : "Ready for uploads"}</span>
              <span className="text-emerald-400">
                {storage ? formatBytes(storage.total_bytes) : "secure"}
              </span>
            </div>
          </Link>
        </div>
      </aside>

      <main className="relative h-full min-w-0 flex-1 overflow-hidden">{children}</main>
    </div>
  );
}
