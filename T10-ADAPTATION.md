# T10 单卡适配说明（T10-ADAPTATION）

> 仓库：`callmefree/basalt-turing`（fork 自 `hicaonmb/basalt-turing`），工作分支：`t10-single`。
> 本文件随 `t10-single` 维护，记录把上游“图灵双卡 TP2”引擎适配到 fn36 单张 Tesla T10（16G, sm_75）的目标、硬件边界、当前状态与构建方法。

## 1. 项目目标

- 上游 `basalt-turing` 提供 `bin/basalt-tp2` / `bin/basalt-vision-tp2`：Qwen4-35B-A3B 在两张 Turing（sm_75，如 2×2080 Ti 22G）上做张量并行（TP2）的独立引擎，需要 NVLink/PCIe P2P。
- 本项目目标：把它适配到 fn36 的**单张** Tesla T10（16G，sm_75，与 2080 Ti 同为 TU102 核心）。单卡没有 TP2 的 P2P/NVLink，需要改为单卡单进程执行路径；模型容量按 16G 显存重新评估（采用 IQ3_XXS 量级）。
- 本阶段已完成：fork/分支/构建环境（A 路）→ 单卡 `NCARD=1` 最小补丁 + `BASALT_TP1` 目标 + 单卡 launcher（本批）→ PR #1 其余可用提交落地 → 原版与单卡目标均在 fn36 容器内 CPU 编译通过。运行时验证（真跑模型）待模型转换后另行安排。

## 2. 硬件与运行环境（fn36）

| 项 | 值 |
| --- | --- |
| 宿主 | fn36（192.168.1.36，hostname T10，Debian 12） |
| GPU | NVIDIA Tesla T10 16GB，sm_75（TU102），驱动 615.78.08 |
| 显存现状 | 挖矿 `pearl-miner` 常驻占用约 5503 MiB（**禁止停止**） |
| 内存 / 磁盘 | RAM 125G；`/workspace` 约 42G 可用 |
| dsh 容器 | 无 GPU 直通（无 nvidia-smi）、无 root、无 nvcc/cmake/ninja/docker socket；gcc 12.2、python 3.11、git 2.39 |
| 构建方式 | 纯 CPU 编译（nvcc 编译不触碰 GPU），不占矿卡、不改驱动 |

## 3. 当前状态（截至 2026-12-21）

- Fork：`callmefree/basalt-turing`，`fork=true`，`parent=hicaonmb/basalt-turing`；clone 自上游 main `417ca5a`。
- 分支：`t10-single`（已推送到 fork）。
- 上游 PR #1（crazyevent，CUDA 12.8 支持）已落地：
  - commit1 `85e243eaa`（TP2 配置放宽 CUDA 下限到 12.8，构建硬前置）— A 路已 cherry-pick。
  - commit2 `f390bb022`（转换器把引擎按 float 读取的张量转 F32）— 已 cherry-pick。
  - commit3 `69dc27480`（`reply=` 键语义 + reply 区间不做 checkpoint）— 已 cherry-pick；与当前 main 在 `sfnx.cpp` 的 1 处冲突按“保留 reply 语义分支”解决。
  - commit4 `502cb9076`（launcher `HOST=` 绑定地址）— 已 cherry-pick。
  - commit5 `c5f35250d`（文档）— 未合并。
- 单卡改造（路线一最小补丁，7 行/5 文件 + 几何守卫）已合入 `t10-single`；构建系统新增 `BASALT_TP1`，产物 `bin/basalt-tp1` / `bin/basalt-vision-tp1`；launcher 支持单卡。
- 构建：**TP2 与 TP1 目标均在 fn36 容器内 CPU 编译成功**（CUDA 12.8.93 + GCC 13.4.0 + CMake 4.5.1 + Ninja 1.13.2，0 error / 0 warning）。
- 运行时验证（加载模型、推理）尚未进行，需 fn36 宿主 GPU 环境与转换好的 IQ3_XXS 模型。

## 4. 单卡改造实现（路线一）

### 4.1 NCARD=1 最小补丁（5 文件 7 行 + 守卫）

| 文件 | 改动 |
| --- | --- |
| `src/models/qwen4exp/tp2/src/card_split.hpp` | `ncard_ok(n)` 下限 `n>=2` → `n>=1`；`all_sound()` 从 1 开始校验；q4_lite `static_assert` 加入 `ncard_ok(1)` 并更新注释/文案 |
| `src/models/qwen4exp/tp2/src/engine.cu` | `onehop` 条件加 `NCARD == 1`（单卡走 a2a 自路径） |
| `src/models/qwen4exp/tp2/src/kernels.cu` | `att_ring_words()` 在 NCARD=1 返回 2；`ring_in_words(rows)` 在 NCARD=1 返回 `2*rows*NP` |
| `src/models/qwen4exp/tp2/src/model.cpp` | `check_cards()` 对 `FNX_NCARD==1` 跳过 IOMMU/BAR1 检查（`#if FNX_HOSTRING || FNX_NCARD == 1`） |
| `src/models/qwen4exp/tp2/src/prefill.cu` | `pf_ring` 本地加数后 `NCARD==1` 早退；`pf_ring_plan` 仅在 `NCARD>1` 构造 |
| `src/models/qwen4exp/tp2/src/model.hpp` | 文案/static_assert 支持 1 卡（几何无改动） |

### 4.2 构建系统

- 新增 CMake option `BASALT_TP1`（独立于 `BASALT_TP2`，可同时开启）。
- `src/models/qwen4exp/qwen4exp.cmake`：把 sm_75 引擎构建抽成 `_basalt_add_tp_engine(target, ncard)`；`basalt-tp2` 用 `FNX_NCARD=2`，`basalt-tp1` 用 `FNX_NCARD=1`；内核分片文件按目标名生成（`basalt-tp1_kernels_p*.cu` / `basalt-tp2_kernels_p*.cu`）。
- `tools/vision/CMakeLists.txt`：`BASALT_TP2 OR BASALT_TP1` 时构建 sm_75 视觉编码器；分别生成 `basalt-vision-tp2` 与 `basalt-vision-tp1`（视觉与卡数无关，两者二进制哈希相同）。
- `cmake/programs.cmake`：每个 TP 引擎依赖其同名视觉 sidecar。

### 4.3 launcher

- `basalt_qwen4-tp2-nvlink-example.sh`：按 `GPUS` 数量自动选引擎——单卡（如 `GPUS=0`）用 `bin/basalt-tp1` + `bin/basalt-vision-tp1`（`TP_TAG=tp1`），两卡及以上保持 `bin/basalt-tp2` + `bin/basalt-vision-tp2`（双卡默认 `GPUS=0,1` 与行为不变）；config/log 按 `TP_TAG` 分名。
- 新增 `basalt_qwen4-tp1-example.sh`：单卡默认 wrapper——`GPUS=0`、`QUANT=iq3s`、`MAX_CONTEXT=65536`、`EXPERT_RAM_GIB=4`，其余变量透传。

### 4.4 后续健壮化（路线三，尚未做）

- 用 `if constexpr (NCARD > 1)` 编译掉永不执行的 ring/merge/peer 路径，减少实例与误触发。
- 清理 `prefill.cu` 中 `[NCARD-1][2]` 零长数组与 0 长度接收缓冲；单卡本地 combine 去除 fp16 往返。
- `KVP_SLOTS` 13 → 11（q4lite 实际 10 个 attention 层 + 1 个 draft 层）。
- 运行时需重点验证：`ring_sum`/`ring_async`/`p.ring_sm` 单卡路径、`pf_ring_plan` 跳过后的 prefill 流程、`check_cards` 豁免后的单卡启动、`ring_in_words`/`att_ring_words` 分配边界。

## 5. 构建方法（fn36，CPU 编译）

工具链在 `/workspace/.tmp`：conda-forge `gcc/g++ 13.4.0` + `cmake 4.5.1` + `ninja 1.13.2`（`toolchain/`），CUDA 12.8.93 toolkit（`cudatk/`，含 nvcc、cudart、cublas/cublasLt、cccl、driver stub）。

```sh
export PATH=/workspace/.tmp/toolchain/bin:/workspace/.tmp/cudatk/bin:$PATH
cmake --preset release -DBASALT_MODELS=qwen4exp \
  -DBASALT_TP2=ON -DBASALT_TP1=ON \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF \
  -DCMAKE_C_COMPILER=/workspace/.tmp/toolchain/bin/x86_64-conda-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=/workspace/.tmp/toolchain/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_CUDA_COMPILER=/workspace/.tmp/cudatk/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/workspace/.tmp/toolchain/bin/x86_64-conda-linux-gnu-g++ \
  -DCUDAToolkit_ROOT=/workspace/.tmp/cudatk
cmake --build --preset release --target basalt-tp2 basalt-vision-tp2 -j $(nproc)
cmake --build --preset release --target basalt-tp1 basalt-vision-tp1 -j $(nproc)
```

### 5.1 构建结果

| 目标 | 耗时 | 步数 | error/warning | 产物 | 大小 |
| --- | ---: | ---: | --- | --- | ---: |
| `basalt-tp2` + `basalt-vision-tp2` | 435s（7m15s） | 65 | 0 / 0 | `bin/basalt-tp2` | 30,775,216 B |
| | | | | `bin/basalt-vision-tp2` | 2,342,208 B |
| `basalt-tp1` + `basalt-vision-tp1` | 444s（7m24s） | 23 | 0 / 0 | `bin/basalt-tp1` | 30,778,168 B |
| | | | | `bin/basalt-vision-tp1` | 2,342,208 B |

- `basalt-tp1` sha256：`67bafcfc662c08c447a7dc9bd127acdd2d344bb0c2a598f1f5f817832c768ca5`；含 `basalt-tp1.*.sm_75.cubin`。
- `EC_POOLS=16` 修改后重建 `basalt-tp1`：431s、20 步、0 error/0 warning，产物 30,786,360 B，sha256 `a10f03dc1a04436402a3cad420ecb360861fa11da2c3ed3943be90f608a6cc3e`（取代上面 67bafcfc 的旧构建）。
- `basalt-vision-tp1` 与 `basalt-vision-tp2` 哈希相同（`b76d531c...`），均含 sm_75 cubin（视觉与卡数无关）。
- `ldd bin/basalt-tp1`：`libcublas.so.12`、`libcublasLt.so.12`、`libcudart.so.12`（解析到 `/workspace/.tmp/cudatk/lib`）、`libcuda.so.1`（容器内 not found，运行时由 fn36 宿主驱动提供）、conda `libstdc++.so.6`/`libgcc_s.so.1` + 系统 `libm/libc/librt/libpthread/libdl`。
- RUNPATH：`/workspace/.tmp/cudatk/lib:/workspace/.tmp/toolchain/lib`（源码构建默认 `BASALT_CUDA_RUNPATH=ON`）。

## 6. IQ3_XXS 量化决定与显存账摘要

用户拍板：模型走 **IQ3_XXS 量级**（IQ4_NL 专家总量 16.875 GiB，单卡 16G 装不下）。实际选型为 **ISTA-DASLab GSQ-RCO IQ3_XXS**（每张量混合精度，见 6.4）。引擎已支持 `T_IQ3_XXS` 的 decode/prefill kernel（`model.cpp` 类型白名单、`moe_mma.cu`、`moe.cuh`、`gguf.cpp` 块尺寸 `{256, 98}`）。

### 6.1 专家字节数（q4lite：NL=40, NEXP=256, FF=512, N=2048）

- 块尺寸（`gguf.cpp`）：IQ3_XXS = 256 权重 / 98 B（3.0625 bpw）；Q4_0 = 32 权重 / 18 B（4.5 bpw）。
- 每专家权重 = gate+up+down = 3 × 512 × 2048 = 3,145,728。
- 转换器默认（`--down-type q4_0`：gate/up 保留 IQ3_XXS，down 重定量 Q4_0）：
  - gate+up：2,097,152 权重 → 8192×98 = 802,816 B（0.766 MiB）
  - down：1,048,576 权重 → 32768×18 = 589,824 B（0.5625 MiB）
  - 每专家 = 1,392,640 B（1.328 MiB）；10240 专家合计 **13.281 GiB**（14.26 GB）。
- 若 `--down-type keep`（全 IQ3_XXS）：每专家 1,204,224 B（1.148 MiB），合计 **11.484 GiB**（需运行时验证 IQ3_XXS down 路径）。
- 对比：IQ4_NL 专家 16.875 GiB。

### 6.2 固定开销与 KV（B 路审计值，单卡 16G）

- 固定：稠密 Q8_0 + 复制项 ≈ 2.385 GiB；DFlash2 ≈ 0.396 GiB；`PF_MARGIN_MIB=2000` ≈ 1.953 GiB → 合计 **≈ 4.734 GiB**。
- int8 KV 每 token：13 slots = 14,976 B；11 slots（裁掉 2 个未用槽）= 12,672 B。
- KV 占用：32K = 0.457/0.387 GiB；64K = 0.914/0.773 GiB；262K = 3.656/3.094 GiB；1M = 14.625/12.375 GiB（16G 不可能）。

### 6.3 显存预算（可用显存按 15.5 GiB 估，需实测）

- 按 GSQ-RCO IQ3_XXS + 方案 B 后专家 **12.902 GiB**（见 6.4）：
- 16G 独占：专家+KV 可用 ≈ 15.5 − 4.734 = **10.766 GiB**。
  - 64K：KV 0.914 → 专家 VRAM ≤ 9.85 → 需 offload **≈ 3.05 GiB（约 2350 专家 / 23%）**。
  - 32K：KV 0.457 → 需 offload ≈ 2.59 GiB（约 20%）。
  - 262K：KV 3.656 → 需 offload ≈ 5.79 GiB（约 44%）。
  - 1M：KV 单项 14.6 GiB > 预算，不可行。
- 与挖矿共存（预算 10 GiB）：专家+KV 可用 ≈ 10 − 4.734 = **5.266 GiB**。
  - 64K：需 offload ≈ 8.55 GiB（约 65%）；32K：≈ 8.09 GiB（约 61%）。
- 对照：纯 IQ3_XXS（无混合类型）专家 11.484 GiB，16G 64K offload ≈ 1.63 GiB；GSQ 原样（不可加载）11.277 GiB；IQ4_NL 16.875 GiB。
- 以上为按常量/块尺寸的静态估算；实际可用显存、真实模型张量大小与 offload 命中率需在 fn36 宿主机实测（`nvidia-smi`/`cudaMemGetInfo`）。
- 单卡 launcher 默认：`QUANT=iq3s`、`MAX_CONTEXT=65536`、`EXPERT_RAM_GIB=4`（16G 独占）；10G 共存形态需按上表调大 `EXPERT_RAM_GIB`（约 9）。

### 6.4 GSQ-RCO IQ3_XXS 混合类型与转换器方案 B

- GSQ-RCO IQ3_XXS 主干（15,537,914,144 B，SHA `6c9edd5e…b033`）是**每张量混合精度**：路由专家类型包含 IQ3_S/IQ2_S/IQ3_XXS/Q4_K（引擎白名单内）以及 **IQ2_XXS / IQ2_XS / IQ1_M**（引擎不支持）。
- 引擎 `check_supported()` 白名单 = `{Q4_K, Q5_K, Q5_1, Q8_0, Q4_0, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S}`；GSQ 中有 **22 个 expert 张量**不在白名单（gate/up 20 个：层 0,1,2,4,5,9,12,14,22,26；down 2 个：层 1 IQ2_XXS、层 2 IQ2_XS）。
- **方案 B（已实现于 `tools/convert/qwen4_split_native.py`）**：对 expert 张量（`ffn_gate_exps/ffn_up_exps/ffn_down_exps`）类型不在白名单内时，dequant → 现有 `basalt_quants` quantizer 重编码为 **Q4_0**；白名单内保持源类型。新增开关 `--unsupported-expert-type {q4_0,error}`（默认 `q4_0`；`error` 遇到不支持类型直接报错），并打印被重编码的张量清单。`--down-type` 仍作用于 `ffn_down_exps`（本模型用 `--down-type keep` 保留 GSQ 原生 down 精度，仅层 1/2 走方案 B）。
- 结果：routed experts **12.902 GiB**（13.804 GB），split-native 约 **28.5 GB**；PLE 用宿主 `Qwen4-35B-A3B-PLE-Q4.gguf`（IQ4_NL，11.52 GB，SHA `2d98fe1c…2c60`）经 `--ple-gguf` 追加。
- 产物输出目录：`/workspace/basalt-models/out/GSQ-IQ3_XXS/`（split-native、mtp rt、dflash pack、expert profile、`tokenizer`、draft_vocab、`tp2-meta.basalt`，meta name `qwen4-35b-a3b-gsq-iq3xxs-tp1`）。
- 正式转换（2026-12-21 17:06–17:21，894s）：`split-native-gsq-iq3xxs-q8ple.gguf` **28,530,508,160 B**（28.531 GB / 26.571 GiB）；911 源张量 → 1022 输出张量；120 个 expert 张量全部在白名单内（直方图 IQ3_S 66 / Q4_0 22 / IQ2_S 22 / IQ3_XXS 10）；22 个不支持源类型全部重编码为 Q4_0；expert 总字节 13,853,786,112 B = **12.9023 GiB**。
- 验收（不占 GPU）：张量数/名字/形状/类型与预期 0 偏差；保留张量字节一致、重编码样本与同路径重算字节完全一致、Q8 样本反量化误差 0.66%、PLE 前缀一致、文件尾对齐 16 B。
- 混合精度池化：40 层产生 **11 种** `(gu_e_stride, down_e_stride)` 组合（超过原 `EC_POOLS=4`）；已将 `model.hpp` 的 `EC_POOLS` 提到 **16** 并重建 `bin/basalt-tp1`（每个池仍保留 256 槽位底线；单层小池不 offload）。

## 7. 红线（必须遵守）

- **不停矿**：`pearl-miner` 保持运行，不释放其显存。
- **不改 GPU 调校**：不改风扇/功耗/频率/电压曲线。
- **不改宿主机基线**：不动内核、驱动、GRUB、`iommu` 等系统配置；不安装 `turing-unlock`。
- **构建只吃 CPU**：nvcc/g++ 编译不占用 GPU；本阶段不运行引擎、不加载模型到显存。
- **凭据保护**：GitHub 凭据仅引用文件位置，不打印、不写入 URL/配置/日志。
- **单写者**：本仓库只有本会话（owner）可写；其他会话只读审计，不抢文件。

## 8. G 批首测注意（单卡）

- **gpu-mode**：`basalt_qwen4-tp2-nvlink-example.sh` 的 write_config 仅在 GPU 列表 ≥2 卡时写 `"gpu-mode": "tensor"`；单卡 `GPUS=0` 不再写（`serve/engine/vision.py` 对单卡 + gpu-mode 直接报错）。
- **环境变量雷区（单卡不要设）**：`FNX_ONEHOP=0`、`FNX_RING_F32=1`、`FNX_PEER=0`、`FNX_PF_RING_SM=1` 会触发负偏移/0 字节分配越界；保持默认 `onehop=true`。
- **MTP 标记**：`qwen4_mtp_lr288` 拷贝的 `experts.txt` 是过期 Q8_0 标记（`gu_type 8`）；实际文件是 `experts-q4_0.bin`，测 MTP 时必须带 `FNX_MTP_EXPERTS=q4_0`（launcher 默认 `MTP_EXPERTS=q4_0` 已导出）。
- **首测配置（tp1 wrapper 默认）**：`PFX_ATTN_I8=0`（保留 sm_75 保护）、`PF_PASS=2`、`CONV_CACHE_MIB=0`、`VISION=0`、`GRAMMAR=0`、`DRAFT=none`；草稿按 `none → mtp(SPEC=3) → dflash2` 递进测速；`temperature=0`，丢弃预热轮。
- **已知非阻断优化项**（agy 健壮化报告）：单卡 `peer_on` 假阳性白占约 148–293 MiB（另有 `ring.pk` 256 KiB 死 VRAM）；`moe_down` 在单卡 512 宽走通用 `k_moe_down` 回退（可补快速路径）。DFlash2/MTP 单卡原生兼容 sm_75。

## 9. N 批复测：批 1 + 批 2 + PF 扫参（2026-12-21，6300MHz，64K，DFlash2）

- **批 1（单卡死通信缓冲裁剪）+ 批 2（FNX_Q4LITE KVP_SLOTS 13→11）控制组 A**（`PF_PASS=2`、`EXPERT_RAM_GIB=4`）：decode **60.4 tok/s**、prefill 1984.5 tok/s、offload **3766/10240（5.2 GiB）**、VRAM free 308 MiB、K/V 自持 111 页 / 最多 220224 positions。相比 G 批（旧二进制 60.0 / 1979.9 / offload 3994 5.5 GiB / K/V 94 页 165888 positions）：批 1 的 ~293 MiB 体现为 VRAM short 1237→943 MiB、offload −228 专家（−0.3 GiB）；批 2 的 KV 节省体现为 KV 容量增加（自持页 94→111、可借槽位置 165888→220224），未进一步减少 offload。
- **`PF_MARGIN_MIB` 原本是编译期常量（2000）**，且 launcher 总是导出 `FNX_PF_PASS`，引擎的 pf_rows/pf_pass 自动挑选（唯一使用该余量的路径）被跳过。新增：`FNX_PF_MARGIN_MIB` 环境变量（默认 2000）；launcher `PF_PASS=auto` 时不导出 `FNX_PF_PASS`，让引擎自动挑选。
- **配置 B**（`PF_PASS=auto`、`FNX_PF_MARGIN_MIB=1024`、`EXPERT_RAM_GIB=3`）：引擎自动挑选 **4096 rows × 2 chunks**（free-after-arena 2389 MiB < 最小档 1112 MiB + KV 1457 MiB + 余量，故取最小档）；offload **2643/10240（3.8 GiB）**，decode **61.3 tok/s**，prefill 1910.8 tok/s。
- **配置 C**（MTP SPEC=3，其余同 B）：decode **60.6 tok/s**，接受率 **177/418 = 42.3%**（Strata 历史 73%），prefill 1901.8 tok/s，offload 2806（4.0 GiB）。
- 说明：本机 free-after-arena（2389 MiB）下，1024 与 2000 两种余量都会落到最小档 4096×2，余量本身未改变选择；B 相对 A 的收益来自自动挑选 4096×2（prefill 缓冲 3028→1112 MiB）与 `EXPERT_RAM_GIB=3`，代价是 prefill 约 −3.7%。
- 报告：`/workspace/.tmp/muse-5a/basalt1221n-retest/report.md`。
