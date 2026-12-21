# T10 单卡适配说明（T10-ADAPTATION）

> 仓库：`callmefree/basalt-turing`（fork 自 `hicaonmb/basalt-turing`），工作分支：`t10-single`。
> 本文件随 `t10-single` 维护，记录把上游“图灵双卡 TP2”引擎适配到 fn36 单张 Tesla T10（16G, sm_75）的目标、硬件边界、当前状态与构建方法。

## 1. 项目目标

- 上游 `basalt-turing` 提供 `bin/basalt-tp2` / `bin/basalt-vision-tp2`：Qwen4-35B-A3B 在两张 Turing（sm_75，如 2×2080 Ti 22G）上做张量并行（TP2）的独立引擎，需要 NVLink/PCIe P2P。
- 本项目目标：把它适配到 fn36 的**单张** Tesla T10（16G，sm_75，与 2080 Ti 同为 TU102 核心）。单卡没有 TP2 的 P2P/NVLink，需要改为单卡单进程执行路径；模型容量也需按 16G 显存重新评估（量化/分层驻留/卸载等）。
- 第一阶段（本文件当前覆盖）：完成 fork、建分支、评估上游 PR #1，并在 fn36 上把**原版 TP2 目标**（未改逻辑）编译通过，证明 CUDA 12.8 + GCC 13 工具链可用，作为后续单卡改造的基线。

## 2. 硬件与运行环境（fn36）

| 项 | 值 |
| --- | --- |
| 宿主 | fn36（192.168.1.36，hostname T10，Debian 12） |
| GPU | NVIDIA Tesla T10 16GB，sm_75（TU102），驱动 615.78.08 |
| 显存现状 | 挖矿 `pearl-miner` 常驻占用约 5503 MiB（**禁止停止**） |
| 内存 / 磁盘 | RAM 125G；`/workspace` 约 61G 可用 |
| dsh 容器 | 无 GPU 直通（无 nvidia-smi）、无 root、无 nvcc/cmake/ninja/docker socket；gcc 12.2、python 3.11、git 2.39 |
| 构建方式 | 纯 CPU 编译（nvcc 编译不触碰 GPU），不占矿卡、不改驱动 |

## 3. 当前状态（截至 2026-12-21）

- Fork：`callmefree/basalt-turing`，`fork=true`，`parent=hicaonmb/basalt-turing`；clone 自上游 main `417ca5a`。
- 分支：`t10-single`（已推送到 fork）。
- 上游 PR #1（crazyevent，CUDA 12.8 支持）评估：5 个 commit 中仅 `85e243eaa`（TP2 配置放宽到 CUDA 12.8）是**构建硬前置**，已 cherry-pick 到 `t10-single`（提交 `3cbf1e316`）；其余 4 个（转换器张量类型、`reply=` 语义、launcher `HOST=`、文档）为运行时/文档修复，非构建前置，**暂不合并**，待 Muse 看完审计再定。其中 `69dc27480` 与当前 main 在 `sfnx.cpp` 有 1 处冲突（main 已接受 `reply` 键但忽略语义）。
- 构建：**原版 TP2 目标在 fn36 容器内 CPU 编译成功**（CUDA 12.8.93 + GCC 13.4.0 + CMake 4.5.1 + Ninja 1.13.2），65 步、0 error、0 warning，构建耗时 435s（7m15s）。产物 `bin/basalt-tp2`（30,775,216 B，含 sm_75 cubin）与 `bin/basalt-vision-tp2`（2,342,208 B，含 sm_75 cubin）。详见第 4 节。
- 单卡适配改造（去 TP2/P2P、单卡执行路径、16G 显存方案）尚未开始。

## 4. 构建方法（fn36，CPU 编译）

上游要求 CUDA 13.0.2+ 与 GCC 13+。为在 T10 上用 CUDA 12.8 构建 TP2 目标：
1. 已 cherry-pick PR #1 的 `85e243eaa`，使 `-DBASALT_TP2=ON` 时 CUDA 下限放宽到 12.8（非 TP2 构建仍要求 13.0.2）。
2. 用 conda-forge 安装 gcc 13.4.0 + cmake 4.5.1 + ninja 1.13.2（`/workspace/.tmp/toolchain`）与 CUDA 12.8.93 toolkit（`/workspace/.tmp/cudatk`：`nvcc`、cudart、cublas/cublasLt 头与库、cccl/cub/thrust、driver stub）。
   - 容器无 root、apt 不可用；自带 gcc 12.2 不满足 GCC 13+ 检查；python3 缺 ensurepip 使 `python3 -m venv` 失败 → 统一用 micromamba/conda-forge，无需 root。
   - 未用 pip venv / CUDA runfile（runfile 约 4.4GB 下载慢，conda cuda-toolkit 约 2GB）。
3. 配置与构建（`BASALT_PYTHON_ENV=OFF` 跳过 uv 环境；`BUILD_TESTING=OFF`）：

```sh
export PATH=/workspace/.tmp/toolchain/bin:/workspace/.tmp/cudatk/bin:$PATH
cmake --preset release -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF \
  -DCMAKE_C_COMPILER=/workspace/.tmp/toolchain/bin/x86_64-conda-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=/workspace/.tmp/toolchain/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_CUDA_COMPILER=/workspace/.tmp/cudatk/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/workspace/.tmp/toolchain/bin/x86_64-conda-linux-gnu-g++ \
  -DCUDAToolkit_ROOT=/workspace/.tmp/cudatk
cmake --build --preset release --target basalt-tp2 basalt-vision-tp2 -j $(nproc)
```

### 4.1 构建结果

- 配置：7.6s（识别 `nvcc 12.8.93`、`GNU 13.4.0`；NVTX off；project CUDA arch 默认 120，TP2/vision-tp2 目标各自设为 `75-real`）。
- 构建：435s（24 并发，65 步，0 error、0 warning）。
- 产物：
  - `bin/basalt-tp2`：30,775,216 B（约 30M），sha256 `2b56cbdd660eb9243804ce6dcdd1648a51d61b91ac18197ff2f8398cf1c76850`；`cuobjdump --list-elf` 含 `basalt-tp2.*.sm_75.cubin`。
  - `bin/basalt-vision-tp2`：2,342,208 B（约 2.4M），sha256 `b76d531c97731fc70768a901c37d5faa89dfa92ca3173c0f04d098f7bf68f842`；含 `basalt-vision-tp2.*.sm_75.cubin`。
- `ldd bin/basalt-tp2`：`libcublas.so.12`、`libcublasLt.so.12`、`libcudart.so.12`（均解析到 `/workspace/.tmp/cudatk/lib`）、`libcuda.so.1`（容器内 not found，无 GPU 直通；运行时由 fn36 宿主驱动提供）、`libstdc++.so.6`/`libgcc_s.so.1`（`/workspace/.tmp/cudatk/lib`）、系统 `libm/libc/librt/libpthread/libdl`。
- `ldd bin/basalt-vision-tp2`：`libstdc++.so.6`/`libgcc_s.so.1` + 系统 libc/libm/libdl（cudart 静态链接）。
- RUNPATH：`/workspace/.tmp/cudatk/lib:/workspace/.tmp/toolchain/lib`（源码构建默认写入，`BASALT_CUDA_RUNPATH=ON`）。

## 5. 红线（必须遵守）

- **不停矿**：`pearl-miner` 保持运行，不释放其显存。
- **不改 GPU 调校**：不改风扇/功耗/频率/电压曲线。
- **不改宿主机基线**：不动内核、驱动、GRUB、`iommu` 等系统配置；不安装 `turing-unlock`。
- **构建只吃 CPU**：nvcc/g++ 编译不占用 GPU；本阶段不运行引擎、不加载模型到显存。
- **凭据保护**：GitHub 凭据仅引用文件位置，不打印、不写入 URL/配置/日志。
- **单写者**：本仓库只有本会话（owner）可写；其他会话只读审计，不抢文件。
