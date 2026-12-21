"""Unit tests for tools/expert_profile.py (stdlib-only, offline, no GPU)."""
import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import expert_profile as ep  # noqa: E402


class TestExpertProfile(unittest.TestCase):
    def test_shipped_files_read_only(self):
        q4_path = ROOT / "src/models/qwen4exp/tp2/data/expert-routes-q4lite.bin"
        d, p = ep.read_fnx_routes(q4_path, 40, 256)
        info = ep.analyze_fnx(d, p, 40, 256)
        self.assertEqual(info["bytes"], 81920)
        self.assertTrue(info["model_cpp_exact_match"])
        self.assertTrue(info["is_uniform"])
        self.assertTrue(info["all_u64_pairs_constant"])
        self.assertEqual(info["decode"]["unique"], 1)
        self.assertEqual(info["decode"]["min"], 100)

        fnx_path = ROOT / "src/models/qwen4exp/tp2/data/expert-routes.bin"
        d2, p2 = ep.read_fnx_routes(fnx_path, 48, 512)
        info2 = ep.analyze_fnx(d2, p2, 48, 512)
        self.assertEqual(info2["bytes"], 196608)
        self.assertFalse(info2["is_uniform"])
        self.assertGreater(info2["decode"]["unique"], 1000)

        prof_path = ROOT / "data/profiles/qwen4exp-40x256.prof"
        hdr, pairs, table = ep.read_prof(prof_path)
        self.assertEqual(hdr["n_layers"], 40)
        self.assertEqual(hdr["n_experts"], 256)
        self.assertEqual(hdr["n_ranked"], 10240)
        self.assertEqual(hdr["file_bytes"], 81940)
        self.assertEqual(len(set(pairs)), 10240)
        self.assertEqual(len(table), 10240)

    def test_fnx_routes_schema_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "routes.bin"
            d = [i for i in range(4 * 8)]
            p = [i * 2 for i in range(4 * 8)]
            data = ep.write_fnx_routes(out, d, p, 4, 8)
            self.assertEqual(len(data), 2 * 4 * 8 * 4)
            self.assertEqual(ep.read_fnx_routes(out, 4, 8), (d, p))

            # Trailing byte must fail (mirrors model.cpp std::fgetc(f) != EOF)
            bad = Path(td) / "trailing.bin"
            bad.write_bytes(data + b"\x00")
            with self.assertRaises(ValueError):
                ep.read_fnx_routes(bad, 4, 8)

            # Truncated byte must fail
            short = Path(td) / "short.bin"
            short.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                ep.read_fnx_routes(short, 4, 8)

            # uint32 overflow fails unless scale_on_overflow=True
            huge = [ep.U32_MAX + 100] + [10] * (4 * 8 - 1)
            with self.assertRaises(ValueError):
                ep.pack_fnx_routes(huge, [0] * (4 * 8), 4, 8)
            scaled = ep.pack_fnx_routes(huge, [0] * (4 * 8), 4, 8, scale_on_overflow=True)
            vals = struct.unpack(f"<{2 * 4 * 8}I", scaled)
            self.assertEqual(vals[0], ep.U32_MAX)

    def test_from_trace_all_formats(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 1. Packed fnx-trace (layer << 16 | expert)
            tr = tdir / "decode.trace.bin"
            entries = [(0 << 16) | 3, (0 << 16) | 3, (2 << 16) | 7, (3 << 16) | 1]
            tr.write_bytes(struct.pack(f"<{len(entries)}I", *entries))
            out_tr = tdir / "from_tr.bin"
            meta_tr = tdir / "from_tr.meta.json"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                rc = ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--format", "fnx-trace", "--input", str(tr),
                    "--out", str(out_tr), "--meta-out", str(meta_tr),
                ])
            self.assertEqual(rc, 0)
            d, p = ep.read_fnx_routes(out_tr, 4, 8)
            self.assertEqual(d[0 * 8 + 3], 2)
            self.assertEqual(d[2 * 8 + 7], 1)
            self.assertEqual(d[3 * 8 + 1], 1)
            self.assertEqual(sum(p), 0)
            self.assertEqual(json.loads(meta_tr.read_text())["provenance"], "real-trace")

            # 2. Merge fnx-counts with --weight
            out_merge = tdir / "merged.bin"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                rc = ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--format", "fnx-counts", "--input", str(out_tr), str(out_tr),
                    "--weight", "3", "--copy-decode-to-prompt",
                    "--out", str(out_merge),
                ])
            self.assertEqual(rc, 0)
            dm, pm = ep.read_fnx_routes(out_merge, 4, 8)
            self.assertEqual(dm[0 * 8 + 3], 12)
            self.assertEqual(pm, dm)

            # 3. --copy-decode-to-prompt refuses when prompt already populated
            with self.assertRaises(ValueError):
                ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--format", "fnx-counts", "--input", str(out_merge),
                    "--copy-decode-to-prompt", "--out", str(tdir / "bad.bin"),
                ])

            # 4. JSONL (all 3 schemas)
            jl = tdir / "trace.jsonl"
            jl.write_text("\n".join([
                json.dumps({"layer": 0, "expert": 1, "count": 4, "phase": "decode"}),
                json.dumps({"layer": 1, "experts": [2, 3, 2], "phase": "prompt"}),
                json.dumps({"phase": "decode", "picks": [[0], [1], [2], [3]]}),
            ]) + "\n")
            out_jl = tdir / "from_jl.bin"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--input", str(jl), "--out", str(out_jl),
                ])
            dj, pj = ep.read_fnx_routes(out_jl, 4, 8)
            self.assertEqual(dj[0 * 8 + 1], 4)
            self.assertEqual(dj[0 * 8 + 0], 1)
            self.assertEqual(dj[3 * 8 + 3], 1)
            self.assertEqual(pj[1 * 8 + 2], 2)
            self.assertEqual(pj[1 * 8 + 3], 1)

            # 5. CSV with header + TSV without header
            csv_p = tdir / "trace.csv"
            csv_p.write_text("layer,expert,count,phase\n0,5,9,decode\n2,4,3,prefill\n")
            tsv_p = tdir / "trace.tsv"
            tsv_p.write_text("1\t6\t2\tprompt\n")
            out_csv = tdir / "from_csv.bin"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--input", str(csv_p), str(tsv_p), "--out", str(out_csv),
                ])
            dc, pc = ep.read_fnx_routes(out_csv, 4, 8)
            self.assertEqual(dc[0 * 8 + 5], 9)
            self.assertEqual(pc[2 * 8 + 4], 3)
            self.assertEqual(pc[1 * 8 + 6], 2)

            # 6. Plain text log
            log_p = tdir / "route.log"
            log_p.write_text("\n".join([
                "INFO layer=0 expert=2 count=5 phase=decode",
                "INFO l=1 experts=[0, 1, 7] phase=prompt",
            ]) + "\n")
            out_log = tdir / "from_log.bin"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--input", str(log_p), "--out", str(out_log),
                ])
            dl, pl = ep.read_fnx_routes(out_log, 4, 8)
            self.assertEqual(dl[0 * 8 + 2], 5)
            self.assertEqual(pl[1 * 8 + 7], 1)

            # 7. Reject truncated fnx-trace and out-of-range ids
            bad_tr = tdir / "bad.trace.bin"
            bad_tr.write_bytes(b"\x01\x02\x03")
            with self.assertRaises(ValueError):
                ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--format", "fnx-trace", "--input", str(bad_tr), "--out", str(tdir / "x.bin"),
                ])
            oor_tr = tdir / "oor.trace.bin"
            oor_tr.write_bytes(struct.pack("<I", (99 << 16) | 1))
            with self.assertRaises(ValueError):
                ep.main([
                    "from-trace", "--layers", "4", "--experts", "8",
                    "--format", "fnx-trace", "--input", str(oor_tr), "--out", str(tdir / "x.bin"),
                ])

    def test_synthetic_corpus_prof_roundtrip_and_compare(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Synthetic Zipf vs Dirichlet vs uniform
            z1 = tdir / "z1.bin"
            z2 = tdir / "z2.bin"
            di = tdir / "dir.bin"
            un = tdir / "uni.bin"
            prof = tdir / "z1.prof"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ep.main(["synthetic", "--preset", "q4lite", "--dist", "zipf", "--seed", "7", "--out", str(z1), "--prof-out", str(prof)])
                ep.main(["synthetic", "--preset", "q4lite", "--dist", "zipf", "--seed", "7", "--out", str(z2)])
                ep.main(["synthetic", "--preset", "q4lite", "--dist", "dirichlet", "--conc", "0.4", "--seed", "9", "--out", str(di)])
                ep.main(["synthetic", "--preset", "q4lite", "--dist", "uniform", "--out", str(un)])
            self.assertEqual(z1.read_bytes(), z2.read_bytes())
            self.assertEqual(z1.stat().st_size, 81920)
            self.assertEqual(prof.stat().st_size, 81940)

            dz1, pz1 = ep.read_fnx_routes(z1, 40, 256)
            ddi, pdi = ep.read_fnx_routes(di, 40, 256)
            same = ep.compare_fnx(dz1, pz1, dz1, pz1, 40, 256)
            diff = ep.compare_fnx(dz1, pz1, ddi, pdi, 40, 256)
            self.assertEqual(same["total_variation"], 0.0)
            self.assertEqual(same["cosine_similarity"], 1.0)
            self.assertEqual(same["spearman_layer_mean"], 1.0)
            self.assertGreater(diff["total_variation"], 0.05)

            # Inspect --json --compare
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ep.main(["inspect", str(un), "--compare", str(z1), "--json"])
            j = json.loads(buf.getvalue())
            self.assertTrue(j["is_uniform"])
            self.assertIn("compare", j)

            # from-prof surrogate preserves monotonic ordering
            surr = tdir / "surr.bin"
            surr_meta = tdir / "surr.meta.json"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ep.main(["from-prof", str(prof), "--out", str(surr), "--meta-out", str(surr_meta)])
            self.assertEqual(json.loads(surr_meta.read_text())["provenance"], "surrogate-from-prof")
            _, orig_pairs, _ = ep.read_prof(prof)
            ds, _ = ep.read_fnx_routes(surr, 40, 256)
            vals_in_rank_order = [ds[l * 256 + e] for l, e in orig_pairs]
            self.assertTrue(all(a >= b for a, b in zip(vals_in_rank_order, vals_in_rank_order[1:])))
            self.assertGreater(vals_in_rank_order[0], vals_in_rank_order[-1])

            # export-prof round-trip
            exported = tdir / "exported.prof"
            with contextlib.redirect_stdout(io.StringIO()):
                ep.main(["export-prof", str(z1), "--preset", "q4lite", "--out", str(exported)])
            self.assertEqual(exported.read_bytes(), prof.read_bytes())

            # from-corpus manifest mode (no fake routing!) + dry-run-synthetic
            corpus_dir = tdir / "corpus"
            corpus_dir.mkdir()
            (corpus_dir / "a.md").write_text("hello world expert routing test\n")
            manifest_dir = tdir / "manifest"
            with contextlib.redirect_stdout(io.StringIO()):
                ep.main(["from-corpus", "--preset", "q4lite", "--input", str(corpus_dir), "--out-dir", str(manifest_dir)])
            m = json.loads((manifest_dir / "corpus-manifest.json").read_text())
            self.assertEqual(m["provenance"], "capture-manifest-only")
            self.assertEqual(m["corpus"]["files"], 1)

            dry_out = tdir / "dry.bin"
            dry_meta = tdir / "dry.meta.json"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ep.main([
                    "from-corpus", "--preset", "q4lite", "--input", str(corpus_dir),
                    "--dry-run-synthetic", "--out", str(dry_out), "--meta-out", str(dry_meta),
                ])
            self.assertEqual(dry_out.stat().st_size, 81920)
            self.assertEqual(json.loads(dry_meta.read_text())["provenance"], "synthetic-dry-run")
            dd, pd = ep.read_fnx_routes(dry_out, 40, 256)
            self.assertFalse(ep.analyze_fnx(dd, pd, 40, 256)["is_uniform"])


if __name__ == "__main__":
    unittest.main()
