from __future__ import annotations

import ast
from collections import Counter
import difflib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import zipfile

import httpx
import polars as pl
import yaml

from gpu1_engine import ensure_coder_backend_ready, resolve_coder_profile
from rampage_contracts import (
    ArtifactStore,
    CodeEngineeringSummary,
    CodeFileChangeItem,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".sql": "sql",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c-header",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".sh": "bash",
    ".md": "markdown",
}
SUPPORTED_EXTENSIONS = sorted(set(CODE_EXTENSIONS.keys()) | {".zip"})
IGNORED_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".next", "dist", "build", ".pytest_cache"}

_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_FILE_BLOCK_RE = re.compile(
    r"<file\s+path=[\"']([^\"']+)[\"']\s*>\s*\n?([\s\S]*?)\n?</file>",
    flags=re.IGNORECASE,
)
_FENCED_FALLBACK_RE = re.compile(
    r"(?:###?\s+|File:\s*|`+)([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)`*\s*\n+```[a-zA-Z0-9_-]*\n([\s\S]*?)\n```"
)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _detect_lang(path_str: str) -> str:
    return CODE_EXTENSIONS.get(Path(path_str).suffix.lower(), "text")


def _clean_rel_path(p: str) -> str:
    norm = p.replace("\\", "/").strip().lstrip("/")
    parts = [seg for seg in norm.split("/") if seg and seg != ".."]
    return "/".join(parts)


def _load_repo_files_from_artifact(store: ArtifactStore, input_uri: str | None) -> dict[str, str]:
    """Loads either a `.zip` multi-file repository or a single source file into `{rel_path: text_content}`."""
    if not input_uri or input_uri == "greenfield://empty":
        return {}

    raw = store.download_bytes(input_uri)
    raw_name = Path(input_uri.split("?", 1)[0]).name
    if re.match(r"^[0-9a-f]{10,12}_.+", raw_name):
        raw_name = raw_name.split("_", 1)[1]
    ext = Path(raw_name).suffix.lower()

    files: dict[str, str] = {}
    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            # Strip common single top-level wrapper folder if present
            top_prefixes = {n.split("/")[0] for n in names if "/" in n and not n.startswith("__MACOSX")}
            strip_top = (
                list(top_prefixes)[0] + "/"
                if len(top_prefixes) == 1 and all(n.startswith(list(top_prefixes)[0] + "/") for n in names if not n.startswith("__MACOSX"))
                else ""
            )
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or info.file_size > 400_000:
                    continue
                rel = info.filename[len(strip_top) :] if strip_top and info.filename.startswith(strip_top) else info.filename
                rel = _clean_rel_path(rel)
                if not rel:
                    continue
                parts = set(rel.split("/"))
                if parts & IGNORED_DIRS or Path(rel).name.startswith("."):
                    continue
                if Path(rel).suffix.lower() in CODE_EXTENSIONS or Path(rel).name in {"Dockerfile", "Makefile"}:
                    try:
                        files[rel] = zf.read(info.filename).decode("utf-8")
                    except UnicodeDecodeError:
                        continue
        return files

    files[_clean_rel_path(raw_name)] = raw.decode("utf-8", errors="replace")
    return files


def _index_repository(files: dict[str, str]) -> list[dict[str, Any]]:
    """Extracts AST / regex symbols, line counts, and intra-repo dependency edges for every file."""
    all_paths = set(files.keys())
    module_to_path: dict[str, str] = {}
    for fp in all_paths:
        if fp.endswith(".py"):
            mod = fp[:-3].replace("/", ".")
            module_to_path[mod] = fp
            if mod.endswith(".__init__"):
                module_to_path[mod[: -len(".__init__")]] = fp

    indexed: list[dict[str, Any]] = []
    for fp, content in sorted(files.items()):
        lang = _detect_lang(fp)
        symbols: list[str] = []
        imports: list[str] = []

        if lang == "python":
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        symbols.append(node.name)
                    elif isinstance(node, ast.Import):
                        for al in node.names:
                            if al.name in module_to_path:
                                imports.append(module_to_path[al.name])
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module in module_to_path:
                            imports.append(module_to_path[node.module])
            except SyntaxError:
                pass
        else:
            for m in re.finditer(
                r"(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|def|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)",
                content,
            ):
                symbols.append(m.group(1))

        indexed.append(
            {
                "file_path": fp,
                "language": lang,
                "line_count": len(content.splitlines()),
                "symbols": symbols[:25],
                "imports": sorted(set(imports)),
            }
        )
    return indexed


def _select_relevant_context_files(
    files: dict[str, str],
    index_meta: list[dict[str, Any]],
    task_prompt: str,
    max_files: int = 12,
) -> list[str]:
    """Ranks repo files via BM25 + AST symbol match + test-file & import-graph neighborhood expansion."""
    if len(files) <= max_files:
        return sorted(files.keys())

    q_toks = [t.lower() for t in _TOKEN_RE.findall(task_prompt) if len(t) >= 2]
    meta_by_path = {m["file_path"]: m for m in index_meta}
    n_docs = len(files)

    df_map: Counter[str] = Counter()
    doc_toks: dict[str, Counter[str]] = {}
    for fp, txt in files.items():
        toks = [t.lower() for t in _TOKEN_RE.findall(f"{fp} {txt}")]
        c = Counter(toks)
        doc_toks[fp] = c
        for ut in c:
            df_map[ut] += 1

    scores: dict[str, float] = {}
    for fp, c in doc_toks.items():
        s = 0.0
        syms_low = {sym.lower() for sym in meta_by_path[fp]["symbols"]}
        for qt in q_toks:
            tf = c.get(qt, 0)
            if tf:
                idf = math.log(((n_docs - df_map[qt] + 0.5) / (df_map[qt] + 0.5)) + 1.0)
                s += idf * (1.0 + math.log1p(tf))
            if qt in syms_low or qt in fp.lower():
                s += 4.0
        if "test" in fp.lower():
            s += 1.5
        scores[fp] = s

    ranked = sorted(files.keys(), key=lambda p: scores[p], reverse=True)
    selected: list[str] = []
    for fp in ranked:
        if len(selected) >= max_files:
            break
        if fp not in selected:
            selected.append(fp)
        for dep in meta_by_path[fp]["imports"]:
            if dep not in selected and len(selected) < max_files:
                selected.append(dep)
    return selected


def _verify_files_in_sandbox(files: dict[str, str]) -> dict[str, Any]:
    """
    Executes isolated static syntax checks (Python AST, JSON, YAML, TOML) AND runs `pytest`
    if test files exist, inside a stripped temporary directory with a hard 15s timeout.
    """
    syntax_errors: list[str] = []
    per_file_valid: dict[str, bool] = {}

    for fp, content in files.items():
        ext = Path(fp).suffix.lower()
        ok = True
        try:
            if ext == ".py":
                ast.parse(content, filename=fp)
            elif ext == ".json":
                json.loads(content)
            elif ext in {".yaml", ".yml"}:
                yaml.safe_load(content)
            elif ext == ".toml":
                import tomllib

                tomllib.loads(content)
        except Exception as exc:
            ok = False
            syntax_errors.append(f"{fp}: {type(exc).__name__}: {exc}")
        per_file_valid[fp] = ok

    has_pytest_files = any(
        fp.endswith(".py") and (Path(fp).name.startswith("test_") or Path(fp).name.endswith("_test.py"))
        for fp in files
    )

    if not syntax_errors and has_pytest_files:
        with tempfile.TemporaryDirectory(prefix="rampage_coder_sbx_") as tmpdir:
            root = Path(tmpdir)
            for fp, content in files.items():
                dest = root / fp
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONPATH": str(root),
                "HOME": str(root),
                "PYTHONDONTWRITEBYTECODE": "1",
                "NO_PROXY": "*",
            }
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "--disable-warnings"],
                cwd=str(root),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out_txt = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()

            m_pass = re.search(r"(\d+)\s+passed", out_txt)
            m_fail = re.search(r"(\d+)\s+(?:failed|error)", out_txt)
            n_pass = int(m_pass.group(1)) if m_pass else 0
            n_fail = int(m_fail.group(1)) if m_fail else (1 if proc.returncode != 0 else 0)

            return {
                "syntax_ok": True,
                "per_file_valid": per_file_valid,
                "ran_pytest": True,
                "pytest_ok": proc.returncode == 0,
                "tests_passed": n_pass,
                "tests_failed": n_fail,
                "duration_ms": dur_ms,
                "terminal_output": out_txt[-3500:],
            }

    return {
        "syntax_ok": len(syntax_errors) == 0,
        "per_file_valid": per_file_valid,
        "ran_pytest": False,
        "pytest_ok": len(syntax_errors) == 0,
        "tests_passed": 0,
        "tests_failed": len(syntax_errors),
        "duration_ms": 0.0,
        "terminal_output": "\n".join(syntax_errors) if syntax_errors else "AST & config syntax verification PASSED.",
    }


def _parse_llm_file_updates(llm_output: str) -> tuple[str, dict[str, str]]:
    """Extracts `<file path="...">...</file>` blocks (or Markdown fenced fallback) and clean engineering overview."""
    cleaned = _THINK_RE.sub("", llm_output).strip()
    updates: dict[str, str] = {}

    for m in _FILE_BLOCK_RE.finditer(cleaned):
        rel = _clean_rel_path(m.group(1))
        body = m.group(2)
        # Strip accidental inner ```lang ... ``` fence if model wrapped code inside <file>
        body_stripped = body.strip()
        if body_stripped.startswith("```") and body_stripped.endswith("```"):
            inner_lines = body_stripped.splitlines()
            if len(inner_lines) >= 2:
                body = "\n".join(inner_lines[1:-1])
        if rel:
            updates[rel] = body.rstrip() + "\n"

    if not updates:
        for fm in _FENCED_FALLBACK_RE.finditer(cleaned):
            rel = _clean_rel_path(fm.group(1))
            if rel:
                updates[rel] = fm.group(2).rstrip() + "\n"

    if not updates:
        raw_fences = re.findall(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)\n```", cleaned)
        ext_map = {
            "python": "py", "py": "py", "sql": "sql", "typescript": "ts", "ts": "ts",
            "javascript": "js", "js": "js", "rust": "rs", "go": "go", "bash": "sh", "sh": "sh",
        }
        for idx_f, (lang_tag, code_body) in enumerate(raw_fences, start=1):
            ext = ext_map.get(lang_tag.strip().lower(), "py")
            fname = f"generated_pipeline.{ext}" if idx_f == 1 else f"module_{idx_f}.{ext}"
            if len(code_body.strip()) >= 20:
                updates[fname] = code_body.rstrip() + "\n"

    overview = _FILE_BLOCK_RE.sub("", cleaned).strip()
    overview = re.sub(r"\n{3,}", "\n\n", overview)[:1800]
    return overview, updates


def _call_coder_llm(
    backend: dict[str, Any],
    messages: list[dict[str, str]],
    max_tokens: int = 4096,
) -> tuple[str, float]:
    """Calls GPU-1 `Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit` (or remote 80B/480B cluster) and measures tok/s."""
    t0 = time.perf_counter()
    with httpx.Client(timeout=180.0) as client:
        models_r = client.get(
            f"{backend['base_url']}/models",
            headers={"Authorization": f"Bearer {backend['api_key']}"},
        )
        served_id = backend["model_id"]
        if models_r.status_code == 200:
            m_list = models_r.json().get("data") or []
            if m_list:
                served_id = m_list[0]["id"]

        resp = client.post(
            f"{backend['base_url']}/chat/completions",
            headers={"Authorization": f"Bearer {backend['api_key']}"},
            json={
                "model": served_id,
                "messages": messages,
                "temperature": 0.15,
                "top_p": 0.85,
                "max_tokens": max_tokens,
            },
        )
        resp.raise_for_status()
        payload = resp.json()

    elapsed = max(time.perf_counter() - t0, 1e-3)
    content = payload["choices"][0]["message"]["content"] or ""
    comp_tokens = int((payload.get("usage") or {}).get("completion_tokens") or max(1, len(content) // 4))
    tok_s = round(comp_tokens / elapsed, 1)
    return content, tok_s


def validate_coder_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_CODE_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected {SUPPORTED_EXTENSIONS}.",
                )
            ],
        )
    files = _load_repo_files_from_artifact(store, req.input_uri)
    if not files:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="EMPTY_CODE_ARCHIVE",
                    message="No readable source files found in uploaded artifact.",
                )
            ],
        )
    return ValidateResponse(
        valid=True,
        inferred_schema={"files_detected": str(len(files))},
        row_count=len(files),
        issues=[],
    )


def run_code_engineering_studio(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        params = req.parameters or {}
        task_prompt = str(
            params.get("task_prompt")
            or "Audit this repository, fix all bugs causing test or edge-case failures, and ensure all unit tests pass."
        ).strip()
        extra_schema_context = str(params.get("schema_context") or "").strip()

        orig_files = _load_repo_files_from_artifact(store, req.input_uri)
        index_meta = _index_repository(orig_files)
        selected_paths = _select_relevant_context_files(orig_files, index_meta, task_prompt)

        # Baseline pre-patch sandbox run (captures initial failing tests before Qwen3-Coder fixes them!)
        baseline_sbx = (
            _verify_files_in_sandbox(orig_files)
            if orig_files
            else {"ran_pytest": False, "tests_passed": 0, "tests_failed": 0, "terminal_output": ""}
        )

        # Wake or start GPU-1 4-bit Qwen3-Coder-30B-A3B-Instruct (automatically offloading idle GPU-1 peers!)
        backend = ensure_coder_backend_ready(verbose=True)

        repo_map_lines = [
            f"- {m['file_path']} ({m['language']}, {m['line_count']} lines) | symbols: {', '.join(m['symbols'][:10]) or 'none'}"
            for m in index_meta
        ]
        context_blocks = [
            f"=== FILE: {fp} ===\n{orig_files[fp]}"
            for fp in selected_paths
        ]

        sys_prompt = (
            "You are Qwen3-Coder running inside the air-gapped Model Rampage Software & Data Engineering Studio.\n"
            "First provide a concise 2-4 bullet root-cause & architecture summary.\n"
            "Then output the COMPLETE updated file content for EVERY modified or newly created file wrapped strictly in XML tags:\n"
            '<file path="relative/path/to/file.py">\n# full complete valid code here (never use placeholders or `...` omissions!)\n</file>\n'
            "Do NOT modify unit test assertions unless the user explicitly asked to add new tests."
        )

        user_parts = [f"## Engineering Task\n{task_prompt}"]
        if extra_schema_context:
            user_parts.append(f"## Referenced Company Dataset / API Schemas\n{extra_schema_context}")
        if repo_map_lines:
            user_parts.append("## Repository File & Symbol Map\n" + "\n".join(repo_map_lines))
        if baseline_sbx.get("ran_pytest") and baseline_sbx.get("tests_failed", 0) > 0:
            user_parts.append(
                f"## Current Failing Test Output (Pre-Fix)\n```\n{baseline_sbx['terminal_output']}\n```"
            )
        if context_blocks:
            user_parts.append("## Source Files\n\n" + "\n\n".join(context_blocks))
        else:
            user_parts.append(
                "## Greenfield Generation\nOutput complete, modern source file(s) wrapped strictly in `<file path=\"...\">...</file>` tags. Include a `tests/test_*.py` suite ONLY if the code uses Python standard library, numpy, or polars; skip `tests/` if it imports external SDKs like transformers/torch so AST verification validates it cleanly."
            )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        raw_llm, tok_s = _call_coder_llm(backend, messages)
        overview, file_updates = _parse_llm_file_updates(raw_llm)

        working_files = dict(orig_files)
        working_files.update(file_updates)
        post_sbx = _verify_files_in_sandbox(working_files)
        self_repairs = 0

        # 1-Pass Agentic Self-Repair if AST syntax or pytest fails on Pass 1
        if (not post_sbx["syntax_ok"] or not post_sbx["pytest_ok"]) and file_updates:
            self_repairs = 1
            messages.append({"role": "assistant", "content": raw_llm})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Sandbox verification reported the following failure:\n"
                        f"```\n{post_sbx['terminal_output']}\n```\n"
                        "Fix the remaining issue and output complete `<file path=\"...\">...</file>` block(s) for the corrected file(s)."
                    ),
                }
            )
            repair_llm, tok_s_2 = _call_coder_llm(backend, messages)
            tok_s = max(tok_s, tok_s_2)
            repair_overview, repair_updates = _parse_llm_file_updates(repair_llm)
            if repair_updates:
                working_files.update(repair_updates)
                file_updates.update(repair_updates)
                if repair_overview:
                    overview = f"{overview}\n\n**Self-Repair Pass:** {repair_overview}"[:1800]
                post_sbx = _verify_files_in_sandbox(working_files)

        # Compute Unified Diffs, Patched ZIP Archive & `code_changes.parquet`
        change_items: list[CodeFileChangeItem] = []
        canvas_files: list[dict[str, Any]] = []
        parquet_rows: list[dict[str, Any]] = []
        total_added = 0
        total_removed = 0

        updated_index = {m["file_path"]: m for m in _index_repository(working_files)}

        for fp in sorted(working_files.keys()):
            old_txt = orig_files.get(fp)
            new_txt = working_files[fp]
            lang = _detect_lang(fp)
            f_valid = bool(post_sbx["per_file_valid"].get(fp, True))
            syms = updated_index.get(fp, {}).get("symbols", [])

            if old_txt is None:
                c_type = "added"
            elif old_txt != new_txt:
                c_type = "modified"
            else:
                c_type = "unchanged"

            diff_lines = list(
                difflib.unified_diff(
                    (old_txt or "").splitlines(),
                    new_txt.splitlines(),
                    fromfile=f"a/{fp}",
                    tofile=f"b/{fp}",
                    lineterm="",
                )
            )
            u_diff = "\n".join(diff_lines)
            n_add = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
            n_rem = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))

            if c_type != "unchanged":
                total_added += n_add
                total_removed += n_rem
                change_items.append(
                    CodeFileChangeItem(
                        file_path=fp,
                        language=lang,
                        change_type=c_type,
                        lines_added=n_add,
                        lines_removed=n_rem,
                        syntax_valid=f_valid,
                        symbols_touched=syms[:12],
                        unified_diff=u_diff,
                    )
                )

            canvas_files.append(
                {
                    "file_path": fp,
                    "language": lang,
                    "change_type": c_type,
                    "lines_added": n_add,
                    "lines_removed": n_rem,
                    "syntax_valid": f_valid,
                    "symbols_touched": syms[:12],
                    "unified_diff": u_diff,
                    "updated_content": new_txt,
                }
            )
            parquet_rows.append(
                {
                    "file_path": fp,
                    "language": lang,
                    "change_type": c_type,
                    "lines_added": n_add,
                    "lines_removed": n_rem,
                    "syntax_valid": f_valid,
                    "symbols_count": len(syms),
                    "unified_diff": u_diff,
                }
            )

        # Sort canvas files so modified/added files appear first in the CodeStudioCanvas file tree
        order_rank = {"modified": 0, "added": 1, "unchanged": 2}
        canvas_files.sort(key=lambda x: (order_rank.get(x["change_type"], 3), x["file_path"]))

        prefix = req.output_prefix.strip("/")
        z_buf = io.BytesIO()
        with zipfile.ZipFile(z_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp, content in sorted(working_files.items()):
                zf.writestr(fp, content.encode("utf-8"))
        patched_zip_uri = store.upload_bytes(
            z_buf.getvalue(),
            f"{prefix}/patched_repo.zip",
            content_type="application/zip",
        )

        pq_df = pl.DataFrame(parquet_rows) if parquet_rows else pl.DataFrame({"file_path": []})
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/code_changes.parquet",
            content_type="application/octet-stream",
        )

        if post_sbx["ran_pytest"] and post_sbx["pytest_ok"]:
            ver_status = "tests_passed"
        elif post_sbx["syntax_ok"] and not post_sbx["ran_pytest"]:
            ver_status = "syntax_verified"
        else:
            ver_status = "tests_failed"

        canvas_uri = store.put_json(
            {
                "chart_type": "code_studio",
                "model_used": backend["model_id"],
                "hardware_profile": backend["hardware_profile"],
                "offloaded_peers": backend.get("offloaded_peers", []),
                "task_prompt": task_prompt,
                "solution_overview": overview or "Applied repository changes and verified in isolated sandbox.",
                "repo_files_indexed": len(orig_files),
                "context_files_selected": len(selected_paths),
                "files_changed_count": len(change_items),
                "total_lines_added": total_added,
                "total_lines_removed": total_removed,
                "syntax_checks_passed": bool(post_sbx["syntax_ok"]),
                "verification_status": ver_status,
                "initial_tests_passed": int(baseline_sbx.get("tests_passed", 0)),
                "initial_tests_failed": int(baseline_sbx.get("tests_failed", 0)),
                "sandbox_tests_passed": int(post_sbx.get("tests_passed", 0)),
                "sandbox_tests_failed": int(post_sbx.get("tests_failed", 0)),
                "self_repair_attempts": self_repairs,
                "generation_tok_per_s": tok_s,
                "baseline_terminal_output": str(baseline_sbx.get("terminal_output", "")),
                "sandbox_terminal_output": str(post_sbx.get("terminal_output", "")),
                "patched_archive_uri": patched_zip_uri,
                "changes_parquet_uri": pq_uri,
                "files": canvas_files,
            },
            f"{prefix}/canvas.json",
        )

        summary = CodeEngineeringSummary(
            model_used=backend["model_id"],
            hardware_profile=backend["hardware_profile"],
            task_prompt=task_prompt,
            solution_overview=overview or "Applied repository changes and verified in isolated sandbox.",
            repo_files_indexed=len(orig_files),
            context_files_selected=len(selected_paths),
            files_changed_count=len(change_items),
            total_lines_added=total_added,
            total_lines_removed=total_removed,
            syntax_checks_passed=bool(post_sbx["syntax_ok"]),
            verification_status=ver_status,
            initial_tests_passed=int(baseline_sbx.get("tests_passed", 0)),
            initial_tests_failed=int(baseline_sbx.get("tests_failed", 0)),
            sandbox_tests_passed=int(post_sbx.get("tests_passed", 0)),
            sandbox_tests_failed=int(post_sbx.get("tests_failed", 0)),
            self_repair_attempts=self_repairs,
            generation_tok_per_s=tok_s,
            patched_archive_uri=patched_zip_uri,
            changes_parquet_uri=pq_uri,
            file_changes=change_items,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=canvas_uri,
            execution_time_ms=elapsed_ms,
            summary=summary,
            warnings=[],
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="failed",
            execution_time_ms=elapsed_ms,
            error_message=f"{type(exc).__name__}: {exc}",
        )
