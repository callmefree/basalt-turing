# basalt-tp1 常驻服务（容器）

2026-12-22 起，fn36 的 GPU 推理服务由 `strata-gsq` 换为常驻容器 **basalt-tp1**（同占 8080 端口，可随时切回）。

## 容器

- **名称**：`basalt-tp1`
- **镜像**：`ghcr.io/niko1221/strata:latest-cuda12`（仅作 CUDA 12 运行时；容器入口被覆盖为 `/workspace/.tmp/basalt-serve/entrypoint.sh`）
- **运行参数**：`--gpus all --restart unless-stopped --stop-timeout 60 --ulimit memlock=-1:-1 -p 8080:8080`
- **挂载**：`/vol2/1000/docker/dsh/workspace:/workspace`；`/vol2/strata-combo/gsq-v0236/state/api-key:/run/basalt/api-key:ro`
- **健康检查**：`/workspace/.tmp/basalt-serve/healthcheck.sh`（读 key 查 `/v1/status` 的 loaded）
- **文件**（宿主机）：`/vol2/1000/docker/dsh/workspace/.tmp/basalt-serve/` 下 `serve.env`、`entrypoint.sh`、`start_container.sh`、`healthcheck.sh`、`verify_serve.py`、`cache/`
- **状态**：`docker ps --filter name=basalt-tp1` → `Up ... (healthy)`

## 服务配置（ABBA 最优）

- 模型 alias：`qwen4-35b-a3b-gsq-iq3xxs-tp1`；权重：`/workspace/basalt-models/out/GSQ-IQ3_XXS/split-native-gsq-iq3xxs-q8ple.gguf`
- `MAX_CONTEXT=262144`（已评估：能加载、decode 与 64K 持平 → 取 262K）
- `EXPERT_RAM_GIB=3`、`PF_PASS=auto`、`FNX_PF_MARGIN_MIB=1024`、`FNX_UNIFIED_POOL=1`、`FNX_COMBINE_F32=0`、`DRAFT=dflash2`、`SPEC=7`、`QUANT=iq3s`、`VISION=0`、`GRAMMAR=0`、`CONV_CACHE_MIB=0`、`PFX_ATTN_I8=0`
- 显存 offset = 0 → **6300 MHz**
- 实测（最终 262K 容器）：512-token greedy decode **74.3 tok/s**（R2；R1 72.0），中文冒烟正常；加载 36.1 s（页缓存热；冷盘更慢）；`loaded=true engine=sfnx`
- 显存：15643 MiB / 16384；`K/V pool (int8) 806592 positions`；`VRAM free 306 MiB`；`2381 of 10240 routed experts (3.0 GiB) in RAM [unified pool]`；`--ulimit memlock=-1` 下 PLE word tables 锁定在 RAM（1.2 s）
- **262K 评估**：262144 可加载（36–42 s）并正常推理，decode 74.3–74.5 tok/s 与 64K 的 74.3 持平；KV 池上限 806592 positions（经 arena 借槽，`K/V pool 5814 MiB` vs 64K 的 1457 MiB）。未做 200K 长上下文压力测试；超长上下文会借走 ExpertCache 槽。若遇长上下文不稳，可把 `serve.env` 的 `MAX_CONTEXT` 改回 `65536` 并 `docker restart basalt-tp1`。

## API（OpenAI / Anthropic 兼容）

- Base：`http://<fn36>:8080/v1`（容器内 `0.0.0.0:8080`）
- **鉴权**：需要 API key（`--api-key-file` 沿用旧 strata 的 key 文件 `/vol2/strata-combo/gsq-v0236/state/api-key` → 容器内 `/run/basalt/api-key` 只读）。请求头 `Authorization: Bearer <key>`（或 `x-api-key`）；无 key → 401。
- 状态：`curl -H "Authorization: Bearer $(cat /vol2/strata-combo/gsq-v0236/state/api-key)" http://127.0.0.1:8080/v1/status`
- 日志：`docker logs --tail 100 basalt-tp1`；文件 `.../.tmp/basalt-serve/cache/qwen4-tp1-8080-server.log`（engine log 路径在 `.../cache/qwen4-tp1-8080-engine-logpath`）

## 常用操作（宿主机）

- 从零启动/重建：`bash /vol2/1000/docker/dsh/workspace/.tmp/basalt-serve/start_container.sh`（会先 `docker rm -f basalt-tp1`；若 8080 被占，先停对方）
- 改配置：编辑 `.../.tmp/basalt-serve/serve.env` → `docker restart basalt-tp1`（约 36 s 重新加载）
- 停止/启动：`docker stop basalt-tp1` / `docker start basalt-tp1`

### 停 basalt 容器，恢复挖矿
```bash
docker stop basalt-tp1
sudo python3 /vol2/t10-405/boot/mem-offset.py -3202   # 挖矿基线 4699MHz（serve 时为 0→6300MHz）
sudo systemctl start pearl-miner.service pearl-miner-watchdog.timer
# 验证: nvidia-smi → 5503 MiB / 100% / 4699 MHz；systemctl is-active pearl-miner.service pearl-miner-watchdog.timer → active
```
（挖矿 → 回 basalt：`sudo systemctl stop pearl-miner-watchdog.timer pearl-miner.service; sudo python3 /vol2/t10-405/boot/mem-offset.py 0; docker start basalt-tp1`）

### 恢复原 strata-gsq（切回）
```bash
docker stop basalt-tp1
docker start strata-gsq
# strata-gsq 原先运行在 6300MHz；若此前设过 -3202，先 sudo python3 /vol2/t10-405/boot/mem-offset.py 0
# 确认: docker ps（strata-gsq healthy）、http://127.0.0.1:8080
```
`strata-gsq` 容器保留未删，原挂载（`/vol2/strata-combo/gsq-v0236:/data` 等）、端口、配置不变。

## 注意

- 8080 同一时间只能给一个服务（basalt-tp1 或 strata-gsq）；`--restart unless-stopped` 会在宿主重启后自动拉起。
- 显存占用 15643 MiB；**不要**与 `pearl-miner` 同时开（16GB 不够）。
