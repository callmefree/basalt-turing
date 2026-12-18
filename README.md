<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

## Local addition: Turing (sm_75) TP2 for Qwen4-35B-A3B

This checkout adds an opt-in **two-card tensor-parallel (TP2)** engine for **Qwen4-35B-A3B** on NVIDIA Turing (`sm_75`,
with NVLink/CUDA P2P), ported from Strata's sFNX split engine. It is a separate executable,
`bin/basalt-tp2`; the Blackwell `bin/basalt` engine and its `.basalt` packs are unchanged.

### What was added

- **Build:** `-DBASALT_TP2=ON` builds `bin/basalt-tp2` for `sm_75` (CUDA architecture `75-real`) with the Qwen4-35B-A3B
  (`q4lite`) geometry and two cards (`FNX_NCARD=2`, `FNX_Q4LITE=1`), and the F16 `sm_75` vision sidecar
  `bin/basalt-vision-tp2` it depends on; the option is off by default and lives in [CMakeLists.txt](CMakeLists.txt) and
  [qwen4exp.cmake](src/models/qwen4exp/qwen4exp.cmake).
- **Engine:** the Qwen4 topology is split across both cards on every layer: query/attention heads, GDN heads,
  routed and shared expert widths, and the output vocabulary. The hyper-connections, router and embeddings are
  replicated; each layer exchanges its partial sums across the cards. K/V pages are split across the cards by
  position; each card computes its partial attention on its pages and the cards merge the partials on the ring,
  while the output heads are split.
- **sm_75 tensor-core kernels:** INT8 tensor-core prompt attention with the sm_75 register software-prefetch pipeline;
  the GDN chunk scan with `mma.sync.aligned.m16n8k8`, single-buffered shared memory (62,480 B / 63,504 B with the fused
  tail norm), multi-tile `NTL=2` occupancy on 16-head splits, and the 64 KiB GDN layout; the prompt-path routed experts
  on Turing's HMMA.1688 (`mma.sync.aligned.m16n8k8`)
  with `ldmatrix.x4` operand loads (`FNX_PFX_MOE_884=1` falls back to the HMMA.884 path for bitwise parity with
  earlier builds, and pre-sm_75 builds keep HMMA.884), software-pipelining the next K-step's raw weights and
  activations into registers while the current HMMA step runs, dequantizing weight tiles to f16 in shared memory and
  computing 32x32 warp corner tiles; QSA active-pool trimming, the 32-row
  Q-resident 16-page tensor-core scorer, 16-bit scores, `uint4`-vectorized warp-coalesced radix select, and the
  decode tensor-core scorer and full-SM parallel decode select (both extended up to `T <= 8`).
  In TP2 decode over NVLink P2P, `k_idx_score_tc_dec` shards the key range across both cards and dual-writes scores,
  with deterministic ascending cell emission. Small-launch fusion keeps decode and prompt passes compact: the shared
  expert's gate/up and down in the routed-expert launches (`FNX_SH_FUSE`), the router and routing in one launch,
  `attn_prep` and `kv_append` in one launch, the QSA indexer's prep and pooling in one launch, the GDN `ab` projection
  beside `qkvz` where shapes allow, and one-barrier hyper-connection reads for short windows (`FNX_HC1`).
- **P2P / NVLink path:** decode sums and the prompt-path exchange use device-memory rings and the prompt P2P push
  (`FNX_HOSTRING=0`), skipping the redundant device-to-device receive copy when peer access is on. The engine checks
  the PCI IOMMU groups (`iommu=pt`) and BAR1 before using it. A prompt chunk's sums run on a copy-engine stream while
  the next chunk computes (`FNX_PF_OVERLAP`), in passes of up to four chunks (`FNX_PF_PASS`).
- **Prompt path:** dense matrices are converted to f16 and multiplied through cuBLAS tensor cores (fp32 accumulation);
  the router runs as an f32 sgemm and the bf16 indexer projections through f32 sgemm. Each chunk's
  hyper-connection read is split across the cards: by default (`FNX_PF_HCSPLIT=2`) each card reads its half of the
  rows and the cards swap the resulting `mixed` rows through host memory (as f16 with `FNX_PF_HCSPLIT_F16=1`), using a
  cublasLt algorithm calibrated at start to give row-count-independent results; `FNX_PF_HCSPLIT=1` keeps the split
  bit-identical to the unsplit read. QSA block selection for prompt rows is split as well: each card selects half of
  the rows for both cards and exchanges the peer's cell lists over NVLink.
- **Qwen4/MTP support:** the `q4lite` shape metadata, a uniform q4lite expert profile
  ([expert-routes-q4lite.bin](src/models/qwen4exp/tp2/data/expert-routes-q4lite.bin)), MTP v2 drafter loading,
  n-gram lookup drafting and the sFNX stdin/stdout request protocol (`GEN`, `BGEN`, `STOP`, `BYIELD`, `QUIT`).
- **Grammar (single-batch and multi-batch):** the `--grammar on` path in the TP2 engine uses Basalt's grammar
  library. It builds the vocabulary from the GGUF tokenizer, enforces JSON Schema, JSON object and tools (raw GBNF
  through the server's `--gbnf-grammar on` raw APIs) and samples under the allow mask from the full logits. The
  single-batch (`BATCH=1`) grammar request disables MTP drafts and ends as `error` when no token is allowed.
  Multi-batch (`BATCH>1`) works too: each batch slot has its own grammar guard, a grammar lane emits one token a
  window with no drafts while the other lanes keep their MTP drafts, and a dead grammar ends only that slot.
  `gprompt` continuation and pause/resume keep the grammar state. The sFNX input path also handles the server's
  held prompts (`PROMPTI`/`PMATCH`/`PFREE` and `#handle`/`#handle+ids` references in `BGEN`/`BGENI`), so the
  Python server's batch and continued requests run end to end.
- **sm_75 vision tower (F16):** the image encoder sidecar is ported to Turing F16 tensor cores.
  A `BASALT_VISION_SM75` build compiles the vision kernels for `sm_75` as `bin/basalt-vision-tp2` (Basalt's own sidecar,
  no Strata runtime): F16 activations and cuBLAS F16 GEMM with F32 accumulation, an `mma.sync.aligned.m16n8k8`
  attention fallback for Turing, and the pack's BF16 projector matrices converted to F16 at load. The CPU path
  remains and the Blackwell `bin/basalt-vision` (BF16) is unchanged. Measured on a 2080 Ti: a picture of 64 image
  tokens took about 28 ms and a picture of 1,400 image tokens about 0.29 s, against about 0.77 s and 36.9 s on the
  CPU path.
- **Runtime and memory:** the verify windows (1..MAXT rows), MTP draft windows and batched windows are captured as
  CUDA graphs and reused (unused uniform batched layouts can be precaptured at start with `FNX_PRECAP=1`); int8 paged
  K/V supports a 1M-token context, `--conversation-cache-mib` parks and reuses conversation prefixes, and
  `FNX_EXPERT_RAM_GIB` with the q4lite expert profile places cold experts in host RAM. The MTP draft experts are
  stored as Q4_0 (`FNX_MTP_EXPERTS`).
- **Tuning switches:** `FNX_PFX_ATTN_I8`, `FNX_PFX_GDN_TC`, `FNX_PF_HCSPLIT=1`, `FNX_DEC_QSA_SHARD`, `FNX_PF_JOB`
  and `FNX_HC1` expose the measured fast paths for A/B runs.
- **Conversion tools:** `tools/convert/qwen4_split_gguf.py`, `qwen4_split_native.py`, `qwen4_mtp_lr288.py`,
  `mtp_qwen4_rt.py`, `draft_vocab.py` and their GGUF/quant libraries (`basalt_gguf.py`, `basalt_quants.py`,
  `basalt_quant_tables.py`); `test_qwen4_split_gguf.py` passes.
- **Docs:** [Qwen4-35B-A3B on two Turing cards](docs/models/qwen4-35b-a3b-tp2.md), linked from the model page and
  the models index.

### Build and run

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON
cmake --build --preset release --target basalt-tp2 basalt-vision-tp2

CUDA_VISIBLE_DEVICES=0,1 bin/basalt-tp2 --serve \
  --native /path/to/split-native-iq4nl-q8ple.gguf \
  --mtp /path/to/mtp-bf16/rt-lr288-v2 \
  --max-context 1048576 --spec 3 --lookup 15 \
  --conversation-cache-mib 4096 --batch 1 --vision
```

The executable speaks the sFNX line protocol. It also mounts in Basalt's own Python server through
`tools/tp2_meta_pack.py` (a metadata/tokenizer pack, with the vision projector when images are enabled: the engine
loads its own native files) and
`tools/tp2_engine.py` (the engine adapter). The engine accepts `--grammar on` and enforces the server's grammar
objects (JSON schema, JSON object, tools and raw GBNF) on solo and batch (`--batch`/`max-running`) windows alike;
the batch path also handles the server's held prompts. A grammar lane takes one row a window (no drafts), while
other batch lanes keep their MTP drafts. Images use Basalt's `bin/basalt-vision-tp2` sidecar (CPU or an sm_75 GPU on
F16 tensor cores). DFlash2 is not built into this target (the MTP drafter and n-gram lookup are). The full
options, conversion commands, server configuration and limits are in the
[TP2 guide](docs/models/qwen4-35b-a3b-tp2.md).

### Example server launcher

[basalt_qwen4-tp2-nvlink-example.sh](basalt_qwen4-tp2-nvlink-example.sh) packages the server mount into a small
`start`/`stop` script. It builds the metadata/tokenizer pack with `tools/tp2_meta_pack.py` and runs Basalt's
`serve.server` through the `tools/tp2_engine.py` adapter; it does not use Strata at runtime. The example contains no
machine-specific paths: `BASALT` defaults to the checkout holding the script, while `BASE` is a placeholder for the
directory holding `split-native-*.gguf`, `tokenizer/` and `mtp-bf16/`.

```sh
# Start in the background; waits for /v1/status loaded=true, then warms the model.
BASE="/path/to/Qwen4-35B-A3B" ./basalt_qwen4-tp2-nvlink-example.sh start

# Foreground mode: prints the ready URL and tails the server and engine logs (Ctrl-C stops).
BASE="/path/to/Qwen4-35B-A3B" ./basalt_qwen4-tp2-nvlink-example.sh up

# Enable strict JSON/tools grammar and use a GPU vision sidecar (GPU 2; 0 is CPU).
BASE="/path/to/Qwen4-35B-A3B" GRAMMAR=1 VISION_GPU=2 ./basalt_qwen4-tp2-nvlink-example.sh restart
```

The defaults are `GRAMMAR=0` (structured/tool grammar off), `VISION_GPU=0` (CPU image encoder), `BATCH=1`,
`QUANT=iq4nl` and `PORT=8095`. `start` and `restart` wait for the server to report `loaded=true` and run the warm-up;
`up` runs in the foreground, prints the ready URL once the server is loaded and continues tailing the logs; `stop`,
`status` and `log` do what their names say. The other overrides (`SPEC`, `LOOKUP`, `MAX_CONTEXT`, `GPUS`, `VISION`,
`CACHE`, `BASALT`, `BASE`) are listed in the script header.

### Benchmark: IQ4_NL

Measured on a two-card Turing (`sm_75`) TP2 setup over NVLink/CUDA P2P, with the IQ4_NL split-native pack, the
`rt-lr288-v2` MTP runtime, `--max-context 1048576`, int8 KV cache, `--spec 3 --lookup 15`, `FNX_EXPERT_RAM_GIB=2.0`,
`--conversation-cache-mib 0` (KV/prefix cache reuse disabled), temperature 0, thinking off, and at most 256 generated
tokens. Prompt token counts were exact at each tier. Prefill is the engine's prompt throughput and decode is its
predicted throughput (MTP enabled).

| Context tier | Metric | IQ4_NL (TP2) |
| --- | --- | ---: |
| Short conversation (common tasks / long replies) | Prefill | **467.8 tok/s** (0.09 s; 40 tok) |
| | Decode | **251.4 tok/s** |
| 32K (31,147 tok) | Prefill | **6,219.3 tok/s** (5.01 s) |
| | Decode | **223.9 tok/s** |
| 200K (194,688 tok) | Prefill | **6,137.6 tok/s** (31.72 s) |
| | Decode | **203.8 tok/s** |
| 500K (486,618 tok) | Prefill | **5,649.7 tok/s** (86.13 s) |
| | Decode | **222.7 tok/s** |
| 800K (778,548 tok) | Prefill | **5,259.5 tok/s** (148.03 s) |
| | Decode | **232.3 tok/s** |

The short-conversation figures are the medians of three runs (prefill 213.7, 470.6 and 467.8 tok/s; decode 221.1,
251.4 and 251.9 tok/s; the first run was cold). The short prefill is a 40-token prompt and is dominated by fixed
overhead. The 200K request stopped after 211 generated tokens; the other long-context requests generated 256.

### System prerequisites

Peak compute throughput and NVLink direct P2P rely on two host kernel-level settings.

**1. Unlock full-speed FP16 Tensor Cores on RTX 2080 Ti (nlzy/turing-unlock)**

Consumer Turing (TU102) caps FP16 Tensor Core (FP32 accumulate) throughput by default. Installing and enabling the
turing-unlock kernel module restores full FP16 Tensor Core speed (the official cuBLAS M=N=K=2048 benchmark rises
from 55.7 to 91.4 TFLOPS; note that power draw under heavy load increases significantly—evaluate cooling and PSU
headroom at your own risk).

Install the module (Debian/Ubuntu example; requires kernel headers and the build toolchain):

```sh
git clone https://github.com/nlzy/turing-unlock.git
cd turing-unlock
make install   # detects the distro, builds and installs the DKMS package, and adds it to initramfs
```

The module does nothing by default unless it is explicitly targeted in the kernel command line. `targets=all`
unlocks all cards; individual cards can be named by their `lspci -D` PCI addresses, for example
`turing_unlock.targets=0000:21:00.0,0000:22:00.0`.

**2. Enable `iommu=pt` (required for TP2 NVLink P2P)**

The TP2 engine's NVLink P2P direct writes verify that every GPU's IOMMU group is in identity (passthrough) mode.
If the kernel defaults to DMA-FQ translation, P2P cannot be enabled and cross-GPU transfers fall back to a slow
host-memory relay (~6 GB/s) or trigger DMAR write faults.

**3. Add both options to the GRUB kernel command line (Ubuntu / Debian)**

```sh
sudo nano /etc/default/grub
```

Add `turing_unlock.targets=all` and `iommu=pt` to `GRUB_CMDLINE_LINUX_DEFAULT`. On Intel platforms where IOMMU is
off by default, or needs explicit enablement, use `intel_iommu=on iommu=pt`:

```text
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash turing_unlock.targets=all iommu=pt"
```

```sh
sudo update-grub
sudo reboot
```

If `turing_unlock` exits with an error during boot, perform a full power-off cycle to release its reserved DMA
buffers before retrying.

**4. Verify after reboot**

```sh
# Confirm both parameters are present in the kernel command line.
cat /proc/cmdline

# Confirm turing_unlock successfully unlocked FP16 Tensor Cores.
journalctl -k -b | grep turing_unlock

# Confirm all GPU IOMMU groups are in identity mode (not DMA-FQ).
cat /sys/kernel/iommu_groups/*/type | sort | uniq -c
```

Both settings are active when all IOMMU groups show identity, `journalctl` confirms `turing_unlock` succeeded, and
the engine startup logs print `NVLink/CUDA P2P enabled between 2 cards`.

### Model download and format reproduction

The TP2 engine uses native files built from the Unsloth GGUF release. The conversion scripts are in
`tools/convert/`: `qwen4_split_native.py`, `qwen4_mtp_lr288.py`, `mtp_qwen4_rt.py`, `qwen4_split_gguf.py` and
`draft_vocab.py`; all are present.

**1. Model and file sources**

- Main model (UD-IQ4_NL), latest MTP and vision encoder (mmproj): [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`HF_ENDPOINT=https://hf-mirror.com` for the mainland China mirror).
- Trunk shard: `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` (21.6 GB).
- Latest MTP (Dec 7+ release): `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB).
- Vision encoder: `mmproj-F16.gguf` (899 MB).
- Alternative n-gram table: `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf` (or `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`, IQ4_NL precision).
- Q8_0 precision n-gram table (PLE): from the Unsloth Q8_0 shard 2, or a standalone `Qwen4-35B-A3B-PLE-Q8_0.gguf` provided by Strata.

**2. Example download command**

```sh
export HF_ENDPOINT=https://hf-mirror.com   # omit if using Hugging Face directly

hf download unsloth/Qwen4-35B-A3B-GGUF \
    UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    mmproj-F16.gguf \
    --local-dir ./qwen4-src
```

Add `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf` to this command if you will use the second IQ4_NL
shard as the PLE source.

**3. One-command conversion and reproduction**

```sh
cd /path/to/basalt
OUT="/path/to/models/Qwen4-35B-A3B"
mkdir -p "$OUT"

# 1) Main model + PLE -> split-native-iq4nl-q8ple.gguf
#    Drops blk.40.*, splits merged tensors, pads HC to LR=288, requantizes down_exps to Q4_0, and appends the PLE.
python3 tools/convert/qwen4_split_native.py \
    --gguf ./qwen4-src/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
    --out "$OUT/split-native-iq4nl-q8ple.gguf"

# 2) Draft vocabulary for the MTP runtime (whole int32 token ids).
#    Start from the shipped English subset, add the CJK scripts, and write the expanded list.
python3 tools/convert/draft_vocab.py \
    --gguf ./qwen4-src/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    --base src/models/qwen4exp/tp2/data/draft_vocab_en.bin \
    --add cjk \
    --out "$OUT/draft_vocab.bin"

# 3) Latest official MTP -> mtp-bf16/rt-lr288-v2
#    Uses mtp_qwen4_rt.py (no +1 norm offset), pads HC to LR=288, and converts the experts to q4_0.
DRAFT_VOCAB="${DRAFT_VOCAB:-$OUT/draft_vocab.bin}"
python3 tools/convert/qwen4_mtp_lr288.py \
    --gguf ./qwen4-src/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --out "$OUT/mtp-bf16/rt-lr288-v2" \
    --vocab "$DRAFT_VOCAB"
```

Passing `UD-IQ4_NL-00002-of-00002.gguf` or `engram-IQ4_NL.gguf_file` as `--ple-gguf` also works; the converter only
warns that the precision is not Q8_0. The MTP converter internally calls `mtp_qwen4_rt.py`; the split-native
converter internally uses `qwen4_split_gguf.py`.

The MTP runtime directory needs `draft_vocab.bin` (whole `int32` token ids). `qwen4_mtp_lr288.py` copies the file
passed to `--vocab`; if you already have a runtime's `draft_vocab.bin`, point `DRAFT_VOCAB` at it and skip the
generation step. `tools/convert/draft_vocab.py` reads the source GGUF tokenizer; the example above starts from the
shipped English subset and adds the CJK scripts, producing the 106,299-id list used by the reference runtime.

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12+ if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # every model: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Optional, to build only some models:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. A build of
some models only, the tests, or a generator of your own: [building](docs/building.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time — `cublas64_13.dll` and `cublasLt64_13.dll` — beside `basalt.exe` or on `PATH`; `doctor` names the cuBLAS DLL
it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

This example uses one Blackwell card. From the Basalt folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and GLM-5.3-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
