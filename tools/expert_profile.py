#!/usr/bin/env python3
"""Generate, convert, inspect, and compare Basalt expert routing profiles.

Two little-endian binary formats are supported (matching the C++ loaders verbatim):

1. ``fnx-routes`` (``FNX_EXPERT_PROFILE`` in ``basalt-tp1`` / ``basalt-tp2``):
   Headerless raw ``uint32`` array of shape ``[2][n_layers][n_experts]``
   (plane 0 = decode tallies, plane 1 = prompt/prefill tallies).
   Loader: ``src/models/qwen4exp/tp2/src/model.cpp`` (``choose_residency``).
   Exact size: ``2 * n_layers * n_experts * 4`` bytes
   (``q4lite`` 40x256 = 81,920 B; ``fnx`` 48x512 = 196,608 B).
   Scoring: ``(d / max(1, sum(d)) + p / max(1, sum(p))) / expert_bytes[l]``.

2. ``prof`` (``--expert-profile`` / ``data/profiles/*.prof`` in ``basalt``):
   Header ``<5I`` = ``(version=1, n_layers, n_experts, slots, n_ranked)``,
   then ``n_ranked`` pairs ``<2H`` ``(layer, expert)`` in descending frequency
   order, then ``n_layers * n_experts`` ``<i`` rank table (``-1`` = unranked).
   Loader: ``src/core/expert_cache.cpp`` (``read_expert_profile``).

Provenance honesty: computing real per-layer expert routing for layers 1..NL-1
requires the full forward pass (not just router weights).  This tool separates:

- **REAL** (``from-trace``): Aggregates captured engine picks/tallies from
  ``FNX_ROUTE_COUNT=1`` (``FNX_ROUTE_FILE``), ``FNX_ROUTE_TRACE=M``
  (``FNX_ROUTE_TRACE_FILE``, packed ``u32`` ``(layer << 16) | expert``), or
  structured ``jsonl`` / ``csv`` / ``tsv`` / ``log`` routing traces.
- **SURROGATE** (``from-prof``): Derives monotonic integer tallies from a real
  rank-only ``.prof`` file (ordering preserved, raw counts discarded).
- **SYNTHETIC / DRY-RUN** (``synthetic``, ``from-corpus --dry-run-synthetic``):
  Reproducible Zipf/Dirichlet/uniform profiles strictly for offline testing.

Examples:
  python3 tools/expert_profile.py inspect \\
      src/models/qwen4exp/tp2/data/expert-routes-q4lite.bin --preset q4lite
  python3 tools/expert_profile.py inspect a.bin --compare b.bin --preset q4lite
  python3 tools/expert_profile.py from-trace --preset q4lite \\
      --format fnx-counts --input r1.bin r2.bin --out real.bin --prof-out real.prof
  python3 tools/expert_profile.py from-trace --preset q4lite \\
      --format fnx-trace --input decode.trace.bin --out real.bin
  python3 tools/expert_profile.py from-corpus --preset q4lite \\
      --input docs/ --out-dir /tmp/capture
  python3 tools/expert_profile.py from-corpus --preset q4lite \\
      --input docs/ --dry-run-synthetic --out /tmp/dryrun.bin
  python3 tools/expert_profile.py synthetic --preset q4lite \\
      --dist zipf --alpha 1.2 --seed 42 --out /tmp/synth-zipf.bin

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

U32_MAX = 0xFFFFFFFF
U16_MAX = 0xFFFF

# (n_layers, n_experts, top_k) from src/models/qwen4exp/tp2/src/model.hpp
PRESETS: dict[str, tuple[int, int, int]] = {"q4lite": (40, 256, 8), "fnx": (48, 512, 10)}
SIZE_TO_PRESET: dict[int, tuple[str, int, int, int]] = {
    2 * nl * ne * 4: (name, nl, ne, tk) for name, (nl, ne, tk) in PRESETS.items()
}
PROF_HDR = struct.Struct("<5I")
TEXT_EXTS = frozenset({
    ".txt", ".md", ".rst", ".py", ".c", ".h", ".cpp", ".hpp", ".cu", ".cuh",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".sh", ".csv", ".tsv", ".log",
})

_LOG_PAIR_RE = re.compile(r"\b(?:layer|lyr|l)\s*[:=]\s*(\d+)\b.*?\b(?:expert|exp|e)\s*[:=]\s*(\d+)\b", re.I)
_LOG_LIST_RE = re.compile(r"\b(?:layer|lyr|l)\s*[:=]\s*(\d+)\b.*?\b(?:experts|topi|picks)\s*[:=]\s*\[([0-9,\s]+)\]", re.I)
_LOG_PHASE_RE = re.compile(r"\b(?:phase|kind|mode)\s*[:=]\s*(decode|prompt|prefill)\b", re.I)
_LOG_COUNT_RE = re.compile(r"\b(?:count|cnt|n)\s*[:=]\s*(\d+)\b", re.I)


def fnx_expected_bytes(n_layers: int, n_experts: int) -> int:
    if n_layers <= 0 or n_experts <= 0:
        raise ValueError(f"invalid shape ({n_layers}, {n_experts})")
    return 2 * n_layers * n_experts * 4


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` atomically via ``<path>.tmp`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def pack_fnx_routes(
    decode: Sequence[int], prompt: Sequence[int], n_layers: int, n_experts: int, *, scale_on_overflow: bool = False
) -> bytes:
    """Pack ``[2][n_layers][n_experts]`` little-endian uint32 tallies."""
    plane = n_layers * n_experts
    if len(decode) != plane or len(prompt) != plane:
        raise ValueError(f"plane size mismatch: decode={len(decode)}, prompt={len(prompt)}, expected={plane}")
    d_vals, p_vals = list(decode), list(prompt)
    for name, vals in (("decode", d_vals), ("prompt", p_vals)):
        if any(v < 0 for v in vals):
            raise ValueError(f"{name} contains negative count")
    peak = max(max(d_vals, default=0), max(p_vals, default=0))
    if peak > U32_MAX:
        if not scale_on_overflow:
            raise ValueError(f"count {peak} exceeds uint32 max ({U32_MAX}); rerun with --scale-on-overflow")
        scale = U32_MAX / float(peak)
        d_vals = [min(U32_MAX, int(round(v * scale))) for v in d_vals]
        p_vals = [min(U32_MAX, int(round(v * scale))) for v in p_vals]
    return struct.pack(f"<{2 * plane}I", *d_vals, *p_vals)


def read_fnx_routes(path: Path, n_layers: int, n_experts: int) -> tuple[list[int], list[int]]:
    """Read and strictly validate ``FNX_EXPERT_PROFILE`` binary (mirrors model.cpp:1606-1611)."""
    want = fnx_expected_bytes(n_layers, n_experts)
    raw = path.read_bytes()
    if len(raw) != want:
        raise ValueError(f"{path}: got {len(raw)} bytes, expected {want} (2 * {n_layers} * {n_experts} * 4 u32 LE)")
    plane = n_layers * n_experts
    vals = struct.unpack(f"<{2 * plane}I", raw)
    return list(vals[:plane]), list(vals[plane:])


def write_fnx_routes(
    path: Path, decode: Sequence[int], prompt: Sequence[int], n_layers: int, n_experts: int, *, scale_on_overflow: bool = False
) -> bytes:
    """Atomically write ``fnx-routes`` and round-trip verify against the loader."""
    data = pack_fnx_routes(decode, prompt, n_layers, n_experts, scale_on_overflow=scale_on_overflow)
    atomic_write_bytes(path, data)
    d_chk, p_chk = read_fnx_routes(path, n_layers, n_experts)
    if len(data) != fnx_expected_bytes(n_layers, n_experts) or len(d_chk) != n_layers * n_experts or len(p_chk) != n_layers * n_experts:
        raise RuntimeError(f"round-trip verification failed for {path}")
    return data


def read_prof(path: Path) -> tuple[dict[str, int], list[tuple[int, int]], list[int]]:
    """Read and validate Basalt ``.prof`` format (mirrors expert_cache.cpp:17-69)."""
    raw = path.read_bytes()
    if len(raw) < PROF_HDR.size:
        raise ValueError(f"{path}: too short to hold 20-byte .prof header ({len(raw)} B)")
    version, nl, ne, slots, n_ranked = PROF_HDR.unpack_from(raw, 0)
    if nl == 0 or ne == 0:
        raise ValueError(f"{path}: invalid .prof dimensions {nl}x{ne}")
    if n_ranked > slots:
        raise ValueError(f"{path}: n_ranked ({n_ranked}) > slots ({slots})")
    pairs_off, table_off, table_bytes = PROF_HDR.size, PROF_HDR.size + n_ranked * 4, nl * ne * 4
    if len(raw) < table_off:
        raise ValueError(f"{path}: truncated pair list ({len(raw)} < {table_off})")
    raw_pairs = struct.unpack_from(f"<{n_ranked * 2}H", raw, pairs_off) if n_ranked else ()
    pairs: list[tuple[int, int]] = []
    for i in range(n_ranked):
        l, e = raw_pairs[2 * i], raw_pairs[2 * i + 1]
        if l >= nl or e >= ne:
            raise ValueError(f"{path}: pair {i} ({l}, {e}) out of range for {nl}x{ne}")
        pairs.append((l, e))
    table: list[int] = []
    if len(raw) >= table_off + table_bytes:
        table = list(struct.unpack_from(f"<{nl * ne}i", raw, table_off))
        if len(raw) != table_off + table_bytes:
            raise ValueError(f"{path}: unexpected trailing bytes ({len(raw)} != {table_off + table_bytes})")
    return {"version": version, "n_layers": nl, "n_experts": ne, "slots": slots, "n_ranked": n_ranked, "file_bytes": len(raw)}, pairs, table


def write_prof(path: Path, n_layers: int, n_experts: int, ranked: Sequence[tuple[int, int]]) -> bytes:
    """Write Basalt ``.prof`` format atomically (mirrors expert_cache.cpp:101-141)."""
    if not (0 < n_layers <= U16_MAX and 0 < n_experts <= U16_MAX):
        raise ValueError(f"dimensions {n_layers}x{n_experts} exceed uint16 .prof limit")
    table = [-1] * (n_layers * n_experts)
    flat_pairs: list[int] = []
    for r, (l, e) in enumerate(ranked):
        if not (0 <= l < n_layers and 0 <= e < n_experts):
            raise ValueError(f"ranked pair ({l}, {e}) out of range for {n_layers}x{n_experts}")
        table[l * n_experts + e] = r
        flat_pairs.extend((l, e))
    n_ranked = len(ranked)
    data = (
        PROF_HDR.pack(1, n_layers, n_experts, n_ranked, n_ranked)
        + (struct.pack(f"<{len(flat_pairs)}H", *flat_pairs) if flat_pairs else b"")
        + struct.pack(f"<{len(table)}i", *table)
    )
    atomic_write_bytes(path, data)
    chk_hdr, chk_pairs, chk_table = read_prof(path)
    if chk_hdr["n_layers"] != n_layers or chk_hdr["n_experts"] != n_experts or chk_pairs != list(ranked) or chk_table != table:
        raise RuntimeError(f"round-trip .prof verification failed for {path}")
    return data


def rank_from_counts(decode: Sequence[int], prompt: Sequence[int], n_layers: int, n_experts: int) -> list[tuple[int, int]]:
    """Rank all (layer, expert) pairs descending by model.cpp combined score."""
    td, tp = float(sum(decode)) or 1.0, float(sum(prompt)) or 1.0
    scored = [(-(decode[l * n_experts + e] / td + prompt[l * n_experts + e] / tp), l, e)
              for l in range(n_layers) for e in range(n_experts)]
    scored.sort()
    return [(l, e) for _, l, e in scored]


def _entropy_bits(vals: Sequence[int]) -> float:
    total = sum(vals)
    return -sum((v / total) * math.log2(v / total) for v in vals if v > 0) if total > 0 else 0.0


def _gini(vals: Sequence[int]) -> float:
    total = sum(vals)
    if not vals or total <= 0:
        return 0.0
    n = len(vals)
    return (2.0 * sum(i * v for i, v in enumerate(sorted(vals), 1))) / (n * total) - (n + 1.0) / n


def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    def _ranks(xs: Sequence[float]) -> list[float]:
        idx = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[idx[j + 1]] == xs[idx[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r

    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (da * db) if da and db else 0.0


def plane_stats(vals: Sequence[int], n_layers: int, n_experts: int) -> dict[str, object]:
    total, unique = sum(vals), len(set(vals))
    zeros = sum(1 for v in vals if v == 0)
    rows = [vals[l * n_experts:(l + 1) * n_experts] for l in range(n_layers)]
    layer_sums = [sum(r) for r in rows]
    max_h = math.log2(n_experts) if n_experts > 1 else 1.0
    entropies = [_entropy_bits(r) for r in rows]
    ginis = [_gini(r) for r in rows]
    topk: dict[str, float] = {}
    for k in (8, 16, 32, 64):
        if k <= n_experts:
            shares = [sum(sorted(r, reverse=True)[:k]) / s for r, s in zip(rows, layer_sums) if s > 0]
            topk[f"top{k}"] = round(sum(shares) / len(shares), 4) if shares else 0.0
    mean_ls = (sum(layer_sums) / len(layer_sums)) if layer_sums else 0.0
    ls_std = math.sqrt(sum((x - mean_ls) ** 2 for x in layer_sums) / len(layer_sums)) if layer_sums else 0.0
    return {
        "sum": total, "min": min(vals) if vals else 0, "max": max(vals) if vals else 0,
        "unique": unique, "zeros": zeros, "zero_frac": round(zeros / len(vals), 4) if vals else 0.0,
        "is_uniform": unique <= 1,
        "layer_sum_min": min(layer_sums) if layer_sums else 0,
        "layer_sum_max": max(layer_sums) if layer_sums else 0,
        "layer_sum_cv": round(ls_std / mean_ls, 4) if mean_ls > 0 else 0.0,
        "entropy_bits_min": round(min(entropies), 4) if entropies else 0.0,
        "entropy_bits_mean": round(sum(entropies) / len(entropies), 4) if entropies else 0.0,
        "entropy_bits_max": round(max(entropies), 4) if entropies else 0.0,
        "entropy_norm_mean": round((sum(entropies) / len(entropies)) / max_h, 4) if entropies else 0.0,
        "gini_mean": round(sum(ginis) / len(ginis), 4) if ginis else 0.0,
        "topk_mass_mean": topk,
    }


def analyze_fnx(decode: Sequence[int], prompt: Sequence[int], n_layers: int, n_experts: int) -> dict[str, object]:
    td, tp = float(sum(decode)) or 1.0, float(sum(prompt)) or 1.0
    combined_i = [int(round((decode[i] / td + prompt[i] / tp) * 1_000_000.0)) for i in range(n_layers * n_experts)]
    d_st, p_st, c_st = plane_stats(decode, n_layers, n_experts), plane_stats(prompt, n_layers, n_experts), plane_stats(combined_i, n_layers, n_experts)
    all_u64_same = False
    if len(decode) == len(prompt) and decode:
        flat = list(decode) + list(prompt)
        all_u64_same = len({flat[i] | (flat[i + 1] << 32) for i in range(0, len(flat), 2)}) <= 1
    return {
        "format": "fnx-routes", "n_layers": n_layers, "n_experts": n_experts,
        "bytes": fnx_expected_bytes(n_layers, n_experts), "model_cpp_exact_match": True,
        "is_uniform": bool(d_st["is_uniform"] and p_st["is_uniform"]),
        "all_u64_pairs_constant": all_u64_same,
        "decode": d_st, "prompt": p_st, "combined_normalized": c_st,
    }


def compare_fnx(
    d1: Sequence[int], p1: Sequence[int], d2: Sequence[int], p2: Sequence[int], n_layers: int, n_experts: int
) -> dict[str, object]:
    def _norm(d: Sequence[int], p: Sequence[int]) -> list[float]:
        td, tp = float(sum(d)) or 1.0, float(sum(p)) or 1.0
        s = [d[i] / td + p[i] / tp for i in range(len(d))]
        tot = sum(s) or 1.0
        return [v / tot for v in s]

    a, b = _norm(d1, p1), _norm(d2, p2)
    tv = 0.5 * sum(abs(x - y) for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    cosine = sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0
    k = min(64, n_experts)
    rhos, overlaps = [], []
    for l in range(n_layers):
        sa, sb = a[l * n_experts:(l + 1) * n_experts], b[l * n_experts:(l + 1) * n_experts]
        rhos.append(_spearman(sa, sb))
        ta = set(sorted(range(n_experts), key=lambda e: sa[e], reverse=True)[:k])
        tb = set(sorted(range(n_experts), key=lambda e: sb[e], reverse=True)[:k])
        overlaps.append(len(ta & tb) / k)
    return {
        "total_variation": round(tv, 4), "cosine_similarity": round(cosine, 4),
        "spearman_layer_min": round(min(rhos), 4),
        "spearman_layer_mean": round(sum(rhos) / len(rhos), 4),
        "spearman_layer_max": round(max(rhos), 4),
        f"top{k}_overlap_mean": round(sum(overlaps) / len(overlaps), 4),
    }


def _format_fnx_report(info: dict[str, object], path: Path, cmp_info: dict[str, object] | None = None) -> str:
    lines = [
        f"file: {path}",
        f"format: {info['format']}  shape: [{info['n_layers']}][{info['n_experts']}]  bytes: {info['bytes']}  model.cpp_exact_match: {info['model_cpp_exact_match']}",
    ]
    if info["is_uniform"]:
        lines.append("WARNING: profile is 100% UNIFORM (constant counts) — slot allocator ignores routing frequency!")
    for plane in ("decode", "prompt", "combined_normalized"):
        st = info[plane]
        assert isinstance(st, dict)
        lines.append(
            f"  {plane:19s}: sum={st['sum']} min={st['min']} max={st['max']} "
            f"unique={st['unique']} zeros={st['zeros']} ({st['zero_frac']*100:.1f}%) "
            f"H={st['entropy_bits_mean']:.3f}b ({st['entropy_norm_mean']*100:.1f}%) "
            f"gini={st['gini_mean']:.3f} layer_cv={st['layer_sum_cv']:.4f} top={st['topk_mass_mean']}"
        )
    if cmp_info:
        lines.append(f"compare: {cmp_info}")
    return "\n".join(lines)


def resolve_shape(
    preset: str | None, layers: int | None, experts: int | None, top_k: int | None, *, hint_bytes: int | None = None
) -> tuple[int, int, int]:
    if preset:
        nl, ne, tk = PRESETS[preset]
        return layers or nl, experts or ne, top_k or tk
    if layers and experts:
        return layers, experts, top_k or 8
    if hint_bytes is not None and hint_bytes in SIZE_TO_PRESET:
        _, nl, ne, tk = SIZE_TO_PRESET[hint_bytes]
        return nl, ne, tk
    raise ValueError("cannot infer shape; pass --preset q4lite|fnx or --layers L --experts E")


def expand_inputs(paths: Sequence[str], *, text_only: bool = False) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"input path does not exist: {p}")
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and (not text_only or child.suffix.lower() in TEXT_EXTS):
                    files.append(child)
    if not files:
        raise ValueError(f"no input files found in: {paths}")
    return files


def _normalize_phase(raw: str | None, default_phase: str) -> str:
    if not raw:
        return default_phase
    val = raw.strip().lower()
    if val in ("decode", "d", "gen"):
        return "decode"
    if val in ("prompt", "prefill", "p", "pf"):
        return "prompt"
    raise ValueError(f"unknown phase {raw!r} (expected decode|prompt|prefill)")


def _add_count(
    decode: list[int], prompt: list[int], nl: int, ne: int, layer: int, expert: int, count: int, phase: str, src: str
) -> None:
    if not (0 <= layer < nl and 0 <= expert < ne):
        raise ValueError(f"{src}: (layer={layer}, expert={expert}) out of range for {nl}x{ne}")
    if count < 0:
        raise ValueError(f"{src}: negative count {count}")
    (decode if phase == "decode" else prompt)[layer * ne + expert] += count


def _ingest_fnx_trace(
    path: Path, decode: list[int], prompt: list[int], nl: int, ne: int, default_phase: str, weight: int
) -> int:
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"{path}: fnx-trace length {len(raw)} is not a multiple of 4 bytes")
    vals = struct.unpack(f"<{len(raw) // 4}I", raw)
    target = decode if default_phase == "decode" else prompt
    for i, entry in enumerate(vals):
        layer, expert = (entry >> 16) & 0xFFFF, entry & 0xFFFF
        if layer >= nl or expert >= ne:
            raise ValueError(f"{path}[{i}]: entry 0x{entry:08x} -> ({layer}, {expert}) out of range for {nl}x{ne}")
        target[layer * ne + expert] += weight
    return len(vals)


def _ingest_fnx_counts(path: Path, decode: list[int], prompt: list[int], nl: int, ne: int, weight: int) -> int:
    d, p = read_fnx_routes(path, nl, ne)
    for i in range(nl * ne):
        decode[i] += d[i] * weight
        prompt[i] += p[i] * weight
    return sum(d) + sum(p)


def _ingest_jsonl(
    path: Path, decode: list[int], prompt: list[int], nl: int, ne: int, default_phase: str, weight: int
) -> int:
    picks = 0
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            src, obj = f"{path}:{lineno}", json.loads(s)
            if not isinstance(obj, dict):
                raise ValueError(f"{src}: expected JSON object")
            phase = _normalize_phase(obj.get("phase") or obj.get("kind"), default_phase)
            cnt = int(obj.get("count", 1)) * weight
            if "picks" in obj and isinstance(obj["picks"], list):
                for l, row in enumerate(obj["picks"]):
                    if not isinstance(row, list):
                        raise ValueError(f"{src}: picks[{l}] must be a list")
                    for e in row:
                        _add_count(decode, prompt, nl, ne, l, int(e), cnt, phase, src)
                        picks += 1
            elif "layer" in obj and "experts" in obj:
                if not isinstance(obj["experts"], list):
                    raise ValueError(f"{src}: experts must be a list")
                for e in obj["experts"]:
                    _add_count(decode, prompt, nl, ne, int(obj["layer"]), int(e), cnt, phase, src)
                    picks += 1
            elif "layer" in obj and "expert" in obj:
                _add_count(decode, prompt, nl, ne, int(obj["layer"]), int(obj["expert"]), cnt, phase, src)
                picks += 1
            else:
                raise ValueError(f"{src}: unrecognized schema (expected layer+expert, layer+experts, or picks)")
    return picks


def _ingest_csv(
    path: Path, decode: list[int], prompt: list[int], nl: int, ne: int, default_phase: str, weight: int, delim: str
) -> int:
    picks, hdr = 0, None
    with open(path, "r", encoding="utf-8", newline="") as f:
        for lineno, row in enumerate(csv.reader(f, delimiter=delim), 1):
            if not row or (len(row) == 1 and not row[0].strip()) or row[0].lstrip().startswith("#"):
                continue
            src = f"{path}:{lineno}"
            if lineno == 1 and any(c.strip().lower() in ("layer", "expert", "lyr") for c in row):
                hdr = {c.strip().lower(): i for i, c in enumerate(row)}
                continue
            if hdr:
                li, ei = hdr.get("layer", hdr.get("lyr")), hdr.get("expert", hdr.get("exp"))
                ci, pi = hdr.get("count", hdr.get("cnt")), hdr.get("phase", hdr.get("kind"))
                if li is None or ei is None:
                    raise ValueError(f"{src}: header missing layer/expert columns")
                l, e = int(row[li]), int(row[ei])
                cnt = (int(row[ci]) if ci is not None and ci < len(row) and row[ci].strip() else 1) * weight
                phase = _normalize_phase(row[pi] if pi is not None and pi < len(row) else None, default_phase)
            else:
                if len(row) < 2:
                    raise ValueError(f"{src}: expected at least 2 columns (layer, expert)")
                l, e = int(row[0]), int(row[1])
                cnt = (int(row[2]) if len(row) >= 3 and row[2].strip() else 1) * weight
                phase = _normalize_phase(row[3] if len(row) >= 4 else None, default_phase)
            _add_count(decode, prompt, nl, ne, l, e, cnt, phase, src)
            picks += 1
    return picks


def _ingest_log(
    path: Path, decode: list[int], prompt: list[int], nl: int, ne: int, default_phase: str, weight: int
) -> int:
    picks = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            src = f"{path}:{lineno}"
            pm, cm = _LOG_PHASE_RE.search(line), _LOG_COUNT_RE.search(line)
            phase = _normalize_phase(pm.group(1) if pm else None, default_phase)
            cnt = (int(cm.group(1)) if cm else 1) * weight
            lm = _LOG_LIST_RE.search(line)
            if lm:
                l = int(lm.group(1))
                for tok in lm.group(2).split(","):
                    if tok.strip():
                        _add_count(decode, prompt, nl, ne, l, int(tok.strip()), cnt, phase, src)
                        picks += 1
                continue
            mp = _LOG_PAIR_RE.search(line)
            if mp:
                _add_count(decode, prompt, nl, ne, int(mp.group(1)), int(mp.group(2)), cnt, phase, src)
                picks += 1
    return picks


def _detect_trace_format(path: Path) -> str:
    suf = path.suffix.lower()
    if suf in (".jsonl", ".ndjson"):
        return "jsonl"
    if suf in (".csv", ".tsv"):
        return suf[1:]
    if suf in (".log", ".txt"):
        return "log"
    if suf == ".bin":
        return "fnx-counts" if path.stat().st_size in SIZE_TO_PRESET else "fnx-trace"
    raise ValueError(f"cannot auto-detect trace format for {path}; pass --format")


def _generate_synthetic_counts(
    nl: int, ne: int, top_k: int, dist: str, *, alpha: float, conc: float,
    decode_tokens: int, prompt_tokens: int, seed: int, uniform_value: int,
) -> tuple[list[int], list[int]]:
    plane = nl * ne
    if dist == "uniform":
        return [uniform_value] * plane, [uniform_value] * plane
    rng = random.Random(seed)
    decode, prompt = [0] * plane, [0] * plane
    for l in range(nl):
        if dist == "zipf":
            w = [1.0 / ((r + 1.0) ** alpha) for r in range(ne)]
            perm = list(range(ne))
            rng.shuffle(perm)
            probs = [0.0] * ne
            for rank, exp in enumerate(perm):
                probs[exp] = w[rank]
        elif dist == "dirichlet":
            probs = [rng.gammavariate(conc, 1.0) for _ in range(ne)]
        else:
            raise ValueError(f"unknown distribution {dist!r}")
        tot = sum(probs) or 1.0
        probs = [x / tot for x in probs]
        p_probs = [max(1e-9, x * rng.uniform(0.75, 1.25)) for x in probs]
        ptot = sum(p_probs)
        p_probs = [x / ptot for x in p_probs]
        base, d_tot, p_tot = l * ne, max(0, decode_tokens * top_k), max(0, prompt_tokens * top_k)
        for e in range(ne):
            decode[base + e] = int(round(probs[e] * d_tot))
            prompt[base + e] = int(round(p_probs[e] * p_tot))
    return decode, prompt


def _corpus_texts(files: Sequence[Path], max_bytes: int = 16 * 1024 * 1024) -> tuple[list[tuple[Path, str]], int]:
    items: list[tuple[Path, str]] = []
    total_bytes = 0
    for path in files:
        if total_bytes >= max_bytes:
            break
        raw = path.read_bytes()[:max_bytes - total_bytes]
        total_bytes += len(raw)
        text = raw.decode("utf-8", errors="replace")
        if path.suffix.lower() == ".jsonl":
            parts = []
            for line in text.splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    val = next((obj[k] for k in ("prompt", "text", "content", "input") if isinstance(obj, dict) and isinstance(obj.get(k), str)), s)
                    parts.append(val)
                except json.JSONDecodeError:
                    parts.append(s)
            text = "\n".join(parts)
        items.append((path, text))
    return items, total_bytes


def _write_meta(meta_out: Path | None, meta: dict[str, object]) -> None:
    if meta_out is not None:
        atomic_write_bytes(meta_out, (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.input)
    fmt = ("prof" if path.suffix.lower() == ".prof" else "fnx-routes") if args.format == "auto" else args.format
    if fmt == "prof":
        hdr, pairs, table = read_prof(path)
        nl, ne = hdr["n_layers"], hdr["n_experts"]
        per_layer = Counter(l for l, _ in pairs)
        info: dict[str, object] = {
            "format": "prof", "read_expert_profile_exact_match": True, **hdr,
            "unique_pairs": len(set(pairs)), "layers_covered": len(per_layer),
            "pairs_per_layer_min": min(per_layer.values()) if per_layer else 0,
            "pairs_per_layer_max": max(per_layer.values()) if per_layer else 0,
            "rank_table_present": bool(table), "note": "rank-only format (no raw routing hit counts stored)",
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"file: {path}")
            print(f"format: prof (v{hdr['version']})  shape: [{nl}][{ne}]  slots={hdr['slots']}  n_ranked={hdr['n_ranked']}  bytes={hdr['file_bytes']}")
            print(f"  read_expert_profile_exact_match: True  unique_pairs={info['unique_pairs']}  layers_covered={info['layers_covered']}/{nl}")
            print("  note: rank-only format (raw hit counts are not stored in .prof)")
        return 0

    nl, ne, _ = resolve_shape(args.preset, args.layers, args.experts, None, hint_bytes=path.stat().st_size)
    decode, prompt = read_fnx_routes(path, nl, ne)
    info = analyze_fnx(decode, prompt, nl, ne)
    cmp_info = None
    if args.compare:
        d2, p2 = read_fnx_routes(Path(args.compare), nl, ne)
        cmp_info = compare_fnx(decode, prompt, d2, p2, nl, ne)
        info["compare"] = {"other": str(args.compare), **cmp_info}
    print(json.dumps(info, indent=2) if args.json else _format_fnx_report(info, path, cmp_info))
    return 0


def cmd_from_trace(args: argparse.Namespace) -> int:
    if args.weight <= 0:
        raise ValueError(f"--weight must be positive, got {args.weight}")
    if args.smooth < 0:
        raise ValueError(f"--smooth must be non-negative, got {args.smooth}")
    files = expand_inputs(args.input)
    hint = files[0].stat().st_size if args.format in ("auto", "fnx-counts") else None
    nl, ne, _ = resolve_shape(args.preset, args.layers, args.experts, None, hint_bytes=hint)
    plane = nl * ne
    decode, prompt, total_picks = [0] * plane, [0] * plane, 0
    for f in files:
        fmt = _detect_trace_format(f) if args.format == "auto" else args.format
        if fmt == "fnx-trace":
            total_picks += _ingest_fnx_trace(f, decode, prompt, nl, ne, args.plane, args.weight)
        elif fmt == "fnx-counts":
            total_picks += _ingest_fnx_counts(f, decode, prompt, nl, ne, args.weight)
        elif fmt == "jsonl":
            total_picks += _ingest_jsonl(f, decode, prompt, nl, ne, args.plane, args.weight)
        elif fmt in ("csv", "tsv"):
            total_picks += _ingest_csv(f, decode, prompt, nl, ne, args.plane, args.weight, "," if fmt == "csv" else "\t")
        elif fmt == "log":
            total_picks += _ingest_log(f, decode, prompt, nl, ne, args.plane, args.weight)
        else:
            raise ValueError(f"unsupported trace format: {fmt}")
    if args.prompt_counts:
        _, p_extra = read_fnx_routes(Path(args.prompt_counts), nl, ne)
        prompt = [prompt[i] + p_extra[i] for i in range(plane)]
    if total_picks == 0:
        raise ValueError("parsed 0 routing picks from input files")
    if args.copy_decode_to_prompt:
        if sum(prompt) > 0:
            raise ValueError("--copy-decode-to-prompt refused because prompt plane is already non-zero")
        prompt = list(decode)
    if args.smooth > 0:
        decode, prompt = [v + args.smooth for v in decode], [v + args.smooth for v in prompt]
    out = Path(args.out)
    write_fnx_routes(out, decode, prompt, nl, ne, scale_on_overflow=args.scale_on_overflow)
    if args.prof_out:
        write_prof(Path(args.prof_out), nl, ne, rank_from_counts(decode, prompt, nl, ne))
    info = analyze_fnx(decode, prompt, nl, ne)
    _write_meta(Path(args.meta_out) if args.meta_out else None, {
        "provenance": "real-trace", "format": "fnx-routes", "inputs": [str(f) for f in files],
        "trace_format": args.format, "total_picks_ingested": total_picks,
        "smooth": args.smooth, "copied_decode_to_prompt": bool(args.copy_decode_to_prompt), "stats": info,
    })
    print(f"[REAL TRACE] wrote {out} ({info['bytes']} B) from {len(files)} file(s), {total_picks} picks", file=sys.stderr)
    print(_format_fnx_report(info, out))
    return 0


def cmd_from_corpus(args: argparse.Namespace) -> int:
    nl, ne, tk = resolve_shape(args.preset, args.layers, args.experts, args.top_k)
    items, total_bytes = _corpus_texts(expand_inputs(args.input, text_only=True))
    total_chars = sum(len(t) for _, t in items)
    total_words = sum(len(t.split()) for _, t in items)
    sha = hashlib.sha256()
    for p, t in items:
        sha.update(p.name.encode("utf-8"))
        sha.update(t.encode("utf-8"))
    digest = sha.hexdigest()
    if not args.dry_run_synthetic:
        out_dir = Path(args.out_dir)
        manifest_path = out_dir / "corpus-manifest.json"
        atomic_write_bytes(manifest_path, (json.dumps({
            "provenance": "capture-manifest-only",
            "note": "No model forward pass was executed. Run basalt-tp1/basalt-tp2 with FNX_ROUTE_COUNT=1 and FNX_ROUTE_FILE=<path> over these prompts to capture real expert tallies.",
            "shape": {"n_layers": nl, "n_experts": ne, "top_k": tk},
            "corpus": {"files": len(items), "bytes": total_bytes, "chars": total_chars, "whitespace_words": total_words, "sha256": digest, "paths": [str(p) for p, _ in items]},
            "capture_env": {
                "FNX_ROUTE_COUNT": "1", "FNX_ROUTE_FILE": str(out_dir / "captured-routes.bin"),
                "FNX_ROUTE_TRACE": "16", "FNX_ROUTE_TRACE_FILE": str(out_dir / "captured-trace.bin"),
            },
        }, indent=2) + "\n").encode("utf-8"))
        print(f"wrote capture manifest: {manifest_path} ({len(items)} files, {total_bytes} B, {total_words} words)")
        print("next step on a GPU host (REAL routing capture):")
        print(f"  FNX_ROUTE_COUNT=1 FNX_ROUTE_FILE={out_dir / 'captured-routes.bin'} \\")
        print(f"  FNX_ROUTE_TRACE=16 FNX_ROUTE_TRACE_FILE={out_dir / 'captured-trace.bin'} \\")
        print("  bin/basalt-tp1 --serve --native <split-native.gguf> ...")
        print(f"  python3 tools/expert_profile.py inspect {out_dir / 'captured-routes.bin'} --preset {args.preset or 'q4lite'}")
        return 0

    if not args.out:
        raise ValueError("--dry-run-synthetic requires --out FILE")
    decode, prompt = _generate_synthetic_counts(
        nl, ne, tk, args.dist, alpha=args.alpha, conc=args.conc,
        decode_tokens=max(1, total_words), prompt_tokens=max(1, total_words),
        seed=int(digest[:16], 16) ^ args.seed, uniform_value=100,
    )
    out = Path(args.out)
    write_fnx_routes(out, decode, prompt, nl, ne)
    if args.prof_out:
        write_prof(Path(args.prof_out), nl, ne, rank_from_counts(decode, prompt, nl, ne))
    info = analyze_fnx(decode, prompt, nl, ne)
    _write_meta(Path(args.meta_out) if args.meta_out else None, {
        "provenance": "synthetic-dry-run", "warning": "NOT real model routing — seeded from corpus text hash for offline testing only",
        "corpus_files": len(items), "corpus_bytes": total_bytes, "corpus_words": total_words, "corpus_sha256": digest,
        "dist": args.dist, "alpha": args.alpha, "conc": args.conc, "seed": args.seed, "stats": info,
    })
    print(f"[SYNTHETIC / DRY-RUN — NOT REAL MODEL ROUTING] wrote {out} ({info['bytes']} B) seeded from {len(items)} corpus file(s), {total_bytes} B, {total_words} words", file=sys.stderr)
    print(_format_fnx_report(info, out))
    return 0


def cmd_from_prof(args: argparse.Namespace) -> int:
    hdr, pairs, _ = read_prof(Path(args.input))
    nl, ne = hdr["n_layers"], hdr["n_experts"]
    decode, prompt = [0] * (nl * ne), [0] * (nl * ne)
    for rank, (l, e) in enumerate(pairs):
        if args.decay == "zipf":
            val = max(1, int(round(args.scale / ((rank + args.offset) ** args.alpha))))
        else:
            val = max(1, int(round(args.scale * (len(pairs) - rank) / len(pairs))))
        decode[l * ne + e] = prompt[l * ne + e] = val
    out = Path(args.out)
    write_fnx_routes(out, decode, prompt, nl, ne, scale_on_overflow=args.scale_on_overflow)
    info = analyze_fnx(decode, prompt, nl, ne)
    _write_meta(Path(args.meta_out) if args.meta_out else None, {
        "provenance": "surrogate-from-prof", "warning": ".prof stores rank ordering only, not raw hit counts",
        "input_prof": args.input, "decay": args.decay, "alpha": args.alpha, "scale": args.scale, "offset": args.offset, "stats": info,
    })
    print(f"[SURROGATE FROM .prof — RANKS ONLY, NOT RAW COUNTS] wrote {out} ({info['bytes']} B) from {args.input} ({len(pairs)} pairs, decay={args.decay})", file=sys.stderr)
    print(_format_fnx_report(info, out))
    return 0


def cmd_synthetic(args: argparse.Namespace) -> int:
    nl, ne, tk = resolve_shape(args.preset, args.layers, args.experts, args.top_k)
    decode, prompt = _generate_synthetic_counts(
        nl, ne, tk, args.dist, alpha=args.alpha, conc=args.conc,
        decode_tokens=args.decode_tokens, prompt_tokens=args.prompt_tokens,
        seed=args.seed, uniform_value=args.uniform_value,
    )
    out = Path(args.out)
    write_fnx_routes(out, decode, prompt, nl, ne)
    if args.prof_out:
        write_prof(Path(args.prof_out), nl, ne, rank_from_counts(decode, prompt, nl, ne))
    info = analyze_fnx(decode, prompt, nl, ne)
    _write_meta(Path(args.meta_out) if args.meta_out else None, {
        "provenance": "synthetic", "warning": "Synthetic distribution for offline testing only — NOT real model routing",
        "dist": args.dist, "alpha": args.alpha, "conc": args.conc, "seed": args.seed,
        "decode_tokens": args.decode_tokens, "prompt_tokens": args.prompt_tokens, "stats": info,
    })
    print(f"[SYNTHETIC — NOT REAL MODEL ROUTING] wrote {out} ({info['bytes']} B) dist={args.dist} seed={args.seed}", file=sys.stderr)
    print(_format_fnx_report(info, out))
    return 0


def cmd_export_prof(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    nl, ne, _ = resolve_shape(args.preset, args.layers, args.experts, None, hint_bytes=in_path.stat().st_size)
    decode, prompt = read_fnx_routes(in_path, nl, ne)
    ranked = rank_from_counts(decode, prompt, nl, ne)
    data = write_prof(Path(args.out), nl, ne, ranked)
    print(f"wrote {args.out} ({len(data)} B, {nl}x{ne}, {len(ranked)} ranked pairs, round-trip verified)")
    return 0


def _add_shape_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=sorted(PRESETS), help="geometry preset (q4lite=40x256, fnx=48x512)")
    p.add_argument("--layers", type=int, help="number of MoE layers (NL)")
    p.add_argument("--experts", type=int, help="number of routed experts per layer (NEXP)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="expert_profile.py", description="Generate, convert, inspect, and compare Basalt expert routing profiles.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("inspect", help="validate binary schema, non-uniformity, entropy, skew, and compare")
    sp.add_argument("input", help="fnx-routes .bin or Basalt .prof file")
    sp.add_argument("--format", choices=("auto", "fnx-routes", "prof"), default="auto")
    _add_shape_args(sp)
    sp.add_argument("--compare", help="optional second fnx-routes .bin to compare against")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("from-trace", help="[REAL] aggregate captured route traces/counts into fnx-routes .bin")
    sp.add_argument("--input", nargs="+", required=True)
    sp.add_argument("--format", choices=("auto", "fnx-trace", "fnx-counts", "jsonl", "csv", "tsv", "log"), default="auto")
    _add_shape_args(sp)
    sp.add_argument("--plane", choices=("decode", "prompt"), default="decode")
    sp.add_argument("--prompt-counts", help="optional fnx-routes .bin providing prompt plane counts to merge")
    sp.add_argument("--copy-decode-to-prompt", action="store_true")
    sp.add_argument("--weight", type=int, default=1)
    sp.add_argument("--smooth", type=int, default=0)
    sp.add_argument("--scale-on-overflow", action="store_true")
    sp.add_argument("--out", required=True)
    sp.add_argument("--prof-out")
    sp.add_argument("--meta-out")
    sp.set_defaults(func=cmd_from_trace)

    sp = sub.add_parser("from-corpus", help="prepare capture manifest from text corpus, or explicit dry-run synthetic")
    sp.add_argument("--input", nargs="+", required=True)
    _add_shape_args(sp)
    sp.add_argument("--top-k", type=int)
    sp.add_argument("--out-dir", default="/tmp/basalt-profile-capture")
    sp.add_argument("--dry-run-synthetic", action="store_true")
    sp.add_argument("--dist", choices=("zipf", "dirichlet"), default="zipf")
    sp.add_argument("--alpha", type=float, default=1.2)
    sp.add_argument("--conc", type=float, default=0.5)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out")
    sp.add_argument("--prof-out")
    sp.add_argument("--meta-out")
    sp.set_defaults(func=cmd_from_corpus)

    sp = sub.add_parser("from-prof", help="[SURROGATE] convert rank-only .prof into monotonic surrogate fnx-routes .bin")
    sp.add_argument("input")
    sp.add_argument("--decay", choices=("zipf", "linear"), default="zipf")
    sp.add_argument("--alpha", type=float, default=0.8)
    sp.add_argument("--scale", type=float, default=1_000_000.0)
    sp.add_argument("--offset", type=float, default=16.0)
    sp.add_argument("--scale-on-overflow", action="store_true")
    sp.add_argument("--out", required=True)
    sp.add_argument("--meta-out")
    sp.set_defaults(func=cmd_from_prof)

    sp = sub.add_parser("synthetic", help="[SYNTHETIC] generate Zipf/Dirichlet/uniform profile for offline testing")
    _add_shape_args(sp)
    sp.add_argument("--top-k", type=int)
    sp.add_argument("--dist", choices=("zipf", "dirichlet", "uniform"), default="zipf")
    sp.add_argument("--alpha", type=float, default=1.2)
    sp.add_argument("--conc", type=float, default=0.5)
    sp.add_argument("--decode-tokens", type=int, default=100_000)
    sp.add_argument("--prompt-tokens", type=int, default=100_000)
    sp.add_argument("--uniform-value", type=int, default=100)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", required=True)
    sp.add_argument("--prof-out")
    sp.add_argument("--meta-out")
    sp.set_defaults(func=cmd_synthetic)

    sp = sub.add_parser("export-prof", help="convert fnx-routes .bin counts into Basalt .prof format")
    sp.add_argument("input")
    _add_shape_args(sp)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_export_prof)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
