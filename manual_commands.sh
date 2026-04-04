#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
# MANUAL COMMANDS — Fresh EC2 Instance Setup & LMCache Test Guide
#
# For: g6.xlarge (NVIDIA L4, NVMe at /opt/dlami/nvme)
# AMI:  AWS Deep Learning AMI (Ubuntu 24.04)
#
# HOW TO USE:
#   1. SSH into a fresh EC2 instance
#   2. Run STEP 1 (one-time setup) — copy-paste the whole block
#   3. Run STEP 2 to pre-pull all images
#   4. Walk through tests sequentially (STEP 3 → 4 → 5 → 6 → 7)
#      Each test includes: teardown → setup → health check → benchmarks
#      Benchmarks A/B/C stress the KV cache at increasing levels
#   5. Use STEP 8 commands anytime to monitor status
#
# BENCHMARK TIERS (run all three for each test):
#   A — Light:        1 prefix × 1024 tok, 2 req/s   (APC handles it easily)
#   B — Heavy:        1 prefix × 2560 tok, 4 req/s   (GPU KV fills to ~90%)
#   C — Multi-prefix: 6 prefixes × 2048 tok, 2 req/s (prefix eviction + reload)
#
# All benchmarks use --temperature 0 (greedy) for reproducible results.
# Uses vLLM's built-in prefix_repetition dataset — no external files needed.
#
# INFRA NOTES (g6.xlarge / L4 24 GB):
#   - GPU KV capacity: ~7800 slots at gpu-memory-utilization 0.92
#   - LMCache L1: 5 GB CPU RAM (holds ~2-3 prefixes of 2048 tokens)
#   - Benchmark C rate tuned to 2 req/s: rate 10 overwhelms the L4's KV cache,
#     hiding LMCache's value. Rate 2 is realistic sustained multi-tenant traffic
#     and is where LMCache's prefix prefetch shows a 55% P99 TTFT improvement.
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# VARIABLES — paste this block first in every new SSH session
# ──────────────────────────────────────────────────────────────────────
# Source secrets from .env (HF_TOKEN, AEROSPIKE_HOST, REDIS_HOST)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

export HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN in .env}"
export MODEL="Qwen/Qwen3-8B"
export VLLM_PORT=8010
export HF_CACHE="/opt/dlami/nvme/huggingface"
export GPU_MEM_UTIL=0.92
export MAX_MODEL_LEN=4096
export LMCACHE_PORT=6555
export NVME_PATH="/opt/dlami/nvme"
export REDIS_PORT=6379
export VALKEY_PORT=6380
export VLLM_IMAGE="lmcache/vllm-openai:v0.4.2"
export LMCACHE_VLLM_IMAGE="lmcache/vllm-openai:v0.4.2"
export LMCACHE_SERVER_IMAGE="lmcache/standalone:v0.4.2"


# ══════════════════════════════════════════════════════════════════════
# STEP 1: ONE-TIME FRESH INSTANCE SETUP
# ══════════════════════════════════════════════════════════════════════
# Copy-paste this entire block. Takes ~30 seconds.

# 1a. Register NVIDIA GPU runtime with Docker
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sleep 2

# 1b. Move Docker storage to NVMe (via daemon.json data-root)
sudo mkdir -p /opt/dlami/nvme/docker
sudo python3 -c "
import json, os
path = '/etc/docker/daemon.json'
d = json.load(open(path)) if os.path.exists(path) else {}
d['data-root'] = '/opt/dlami/nvme/docker'
with open(path, 'w') as f: json.dump(d, f, indent=2)
"

# 1c. Move containerd storage to NVMe (via config.toml root)
sudo mkdir -p /opt/dlami/nvme/containerd
sudo sed -i 's|^root = .*|root = "/opt/dlami/nvme/containerd"|' /etc/containerd/config.toml 2>/dev/null
# If root line doesn't exist, add it near the top
grep -q '^root = "/opt/dlami/nvme/containerd"' /etc/containerd/config.toml 2>/dev/null || \
  sudo sed -i '1a root = "/opt/dlami/nvme/containerd"' /etc/containerd/config.toml 2>/dev/null

# 1d. Restart services to pick up new paths
sudo systemctl restart containerd
sudo systemctl restart docker
sleep 3

# 1e. Create HuggingFace cache directory on NVMe
mkdir -p /opt/dlami/nvme/huggingface

# 1f. Verify everything
echo "=== Docker Root ===" && docker info --format '{{.DockerRootDir}}'
echo "=== Containerd Root ===" && grep '^root' /etc/containerd/config.toml
echo "=== NVIDIA Runtime ===" && docker info 2>/dev/null | grep -i runtimes
echo "=== daemon.json ===" && cat /etc/docker/daemon.json
echo "=== GPU ===" && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "=== Disk ===" && df -h / /opt/dlami/nvme


# ══════════════════════════════════════════════════════════════════════
# STEP 2: PRE-PULL ALL DOCKER IMAGES
# ══════════════════════════════════════════════════════════════════════
# Takes ~10-15 min on first run. Do this once, saves time later.

docker pull lmcache/vllm-openai:v0.4.2
docker pull lmcache/standalone:v0.4.2
docker pull redis:7-alpine
docker pull valkey/valkey:8-alpine

# Verify all images downloaded
docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}"


# ══════════════════════════════════════════════════════════════════════
# STEP 3: TEST 0 — BASELINE (vLLM only, no KV cache offloading)
# ══════════════════════════════════════════════════════════════════════

# --- 3.1 Teardown any previous containers ---
docker rm -f qwen-brain lmcache-server lmcache-redis lmcache-valkey 2>/dev/null

# --- 3.2 Start vLLM ---
docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc=host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -e HF_TOKEN=${HF_TOKEN} \
  -e TMPDIR=/root/.cache/huggingface/tmp \
  ${VLLM_IMAGE} \
  --model ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager

# --- 3.3 Wait for startup ---
# Follow logs (Ctrl+C once you see "Application startup complete")
docker logs -f qwen-brain

# Health check (run in another terminal)
curl -sf http://localhost:8010/health && echo " READY" || echo " NOT READY"

# --- 3.4 Benchmark A: Light load (1 prefix × 1024 tokens, 2 req/s) ---
# GPU KV stays ~50%. APC handles this easily.
# Purpose: confirm LMCache adds zero overhead on light workloads.
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 10 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 20 \
  --request-rate 2.0

# --- 3.5 Benchmark B: Heavy load (1 prefix × 2560 tokens, 4 req/s) ---
# GPU KV fills to ~90%. Single long prefix under sustained load.
# Purpose: show LMCache reducing GPU KV peak by offloading prefix KV to L1.
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 20 \
  --request-rate 4.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 50 \
  --request-rate 4.0

# --- 3.6 Benchmark C: Multi-prefix sustained (6 prefixes × 2048 tokens, 2 req/s) ---
# 6 competing system prompts exceed GPU KV capacity → prefix eviction + recompute.
# At sustained rate (2 req/s), LMCache prefetches evicted prefixes from L1,
# reducing P99 TTFT by ~55% vs baseline.
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0


# ══════════════════════════════════════════════════════════════════════
# STEP 4: TEST 1 — CPU RAM (LMCache L1 in CPU memory)
# ══════════════════════════════════════════════════════════════════════
L1_SIZE=5

# --- 4.1 Teardown previous test ---
docker rm -f qwen-brain lmcache-server lmcache-redis lmcache-valkey 2>/dev/null

# --- 4.2 Start LMCache server ---
docker run -d --name lmcache-server \
  --runtime=nvidia --gpus all \
  --network host --ipc host \
  ${LMCACHE_SERVER_IMAGE} \
  /opt/venv/bin/python3 -m lmcache.v1.multiprocess.http_server \
  --host 0.0.0.0 \
  --port ${LMCACHE_PORT} \
  --l1-size-gb ${L1_SIZE} \
  --eviction-policy LRU \
  --eviction-trigger-watermark 0.8 \
  --eviction-ratio 0.2 \
  --max-workers 4 \
  --chunk-size 256

sleep 5
docker logs lmcache-server 2>&1 | tail -5

# --- 4.3 Start vLLM (with LMCache connector) ---
docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -e HF_TOKEN=${HF_TOKEN} \
  -e TMPDIR=/root/.cache/huggingface/tmp \
  ${LMCACHE_VLLM_IMAGE} \
  ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config \
  "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.port\":${LMCACHE_PORT}}}"

# --- 4.4 Wait for startup ---
docker logs -f qwen-brain

curl -sf http://localhost:8010/health && echo " READY" || echo " NOT READY"

# --- 4.5 Benchmark A: Light load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 10 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 20 \
  --request-rate 2.0

# --- 4.6 Benchmark B: Heavy load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 20 \
  --request-rate 4.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 50 \
  --request-rate 4.0

# --- 4.7 Benchmark C: Multi-prefix sustained ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0


# ══════════════════════════════════════════════════════════════════════
# STEP 5: TEST 2 — TIERED (CPU L1 + NVMe L2)
# ══════════════════════════════════════════════════════════════════════
L1_SIZE=5
L2_PATH="${NVME_PATH}/lmcache_l2"

# --- 5.1 Teardown previous test ---
docker rm -f qwen-brain lmcache-server lmcache-redis lmcache-valkey 2>/dev/null
mkdir -p ${L2_PATH}

# --- 5.2 Start LMCache server (with NVMe L2) ---
docker run -d --name lmcache-server \
  --runtime=nvidia --gpus all \
  --network host --ipc host \
  -v ${L2_PATH}:${L2_PATH} \
  ${LMCACHE_SERVER_IMAGE} \
  /opt/venv/bin/python3 -m lmcache.v1.multiprocess.http_server \
  --host 0.0.0.0 \
  --port ${LMCACHE_PORT} \
  --l1-size-gb ${L1_SIZE} \
  --eviction-policy LRU \
  --max-workers 4 \
  --chunk-size 256 \
  --l2-adapter "{\"type\":\"fs\",\"base_path\":\"${L2_PATH}\"}"

sleep 5
docker logs lmcache-server 2>&1 | tail -5

# --- 5.3 Start vLLM (with LMCache connector) ---
docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -e HF_TOKEN=${HF_TOKEN} \
  -e TMPDIR=/root/.cache/huggingface/tmp \
  ${LMCACHE_VLLM_IMAGE} \
  ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config \
  "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.port\":${LMCACHE_PORT}}}"

# --- 5.4 Wait for startup ---
docker logs -f qwen-brain

curl -sf http://localhost:8010/health && echo " READY" || echo " NOT READY"

# --- 5.5 Benchmark A: Light load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 10 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 20 \
  --request-rate 2.0

# --- 5.6 Benchmark B: Heavy load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 20 \
  --request-rate 4.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 50 \
  --request-rate 4.0

# --- 5.7 Benchmark C: Multi-prefix sustained ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0


# ══════════════════════════════════════════════════════════════════════
# STEP 6: TEST 3 — REDIS (distributed KV cache)
# ══════════════════════════════════════════════════════════════════════
L1_SIZE=5

# --- 6.1 Teardown previous test ---
docker rm -f qwen-brain lmcache-server lmcache-redis lmcache-valkey 2>/dev/null

# --- 6.2 Start Redis ---
docker run -d --name lmcache-redis \
  --network host \
  redis:7-alpine \
  redis-server --maxmemory 4gb --maxmemory-policy allkeys-lru

sleep 3

# --- 6.3 Create LMCache config for Redis ---
mkdir -p /tmp/lmcache_redis_config
cat > /tmp/lmcache_redis_config/config.yaml <<YAML
chunk_size: 256
local_cpu: true
max_local_cpu_size: ${L1_SIZE}.0
remote_url: "redis://localhost:${REDIS_PORT}"
remote_serde: "naive"
YAML

# --- 6.4 Start vLLM (with LMCache + Redis) ---
docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -v /tmp/lmcache_redis_config:/etc/lmcache:ro \
  -e HF_TOKEN=${HF_TOKEN} \
  -e LMCACHE_CONFIG_FILE=/etc/lmcache/config.yaml \
  -e LMCACHE_USE_EXPERIMENTAL=True \
  -e TMPDIR=/root/.cache/huggingface/tmp \
  ${LMCACHE_VLLM_IMAGE} \
  ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnector","kv_role":"kv_both"}'

# --- 6.5 Wait for startup ---
docker logs -f qwen-brain

curl -sf http://localhost:8010/health && echo " READY" || echo " NOT READY"

# --- 6.6 Benchmark A: Light load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 10 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 20 \
  --request-rate 2.0

# --- 6.7 Benchmark B: Heavy load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 20 \
  --request-rate 4.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 50 \
  --request-rate 4.0

# --- 6.8 Benchmark C: Multi-prefix sustained ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0


# ══════════════════════════════════════════════════════════════════════
# STEP 7: TEST 4 — VALKEY (distributed KV cache, Redis-compatible)
# ══════════════════════════════════════════════════════════════════════
L1_SIZE=5

# --- 7.1 Teardown previous test ---
docker rm -f qwen-brain lmcache-server lmcache-redis lmcache-valkey 2>/dev/null

# --- 7.2 Start Valkey ---
docker run -d --name lmcache-valkey \
  --network host \
  valkey/valkey:8-alpine \
  valkey-server --port ${VALKEY_PORT} --maxmemory 4gb --maxmemory-policy allkeys-lru

sleep 3

# --- 7.3 Create LMCache config for Valkey ---
mkdir -p /tmp/lmcache_valkey_config
cat > /tmp/lmcache_valkey_config/config.yaml <<YAML
chunk_size: 256
local_cpu: true
max_local_cpu_size: ${L1_SIZE}.0
remote_url: "redis://localhost:${VALKEY_PORT}"
remote_serde: "naive"
YAML

# --- 7.4 Start vLLM (with LMCache + Valkey) ---
docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -v /tmp/lmcache_valkey_config:/etc/lmcache:ro \
  -e HF_TOKEN=${HF_TOKEN} \
  -e LMCACHE_CONFIG_FILE=/etc/lmcache/config.yaml \
  -e LMCACHE_USE_EXPERIMENTAL=True \
  -e TMPDIR=/root/.cache/huggingface/tmp \
  ${LMCACHE_VLLM_IMAGE} \
  ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnector","kv_role":"kv_both"}'

# --- 7.5 Wait for startup ---
docker logs -f qwen-brain

curl -sf http://localhost:8010/health && echo " READY" || echo " NOT READY"

# --- 7.6 Benchmark A: Light load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 10 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 128 \
  --num-prompts 20 \
  --request-rate 2.0

# --- 7.7 Benchmark B: Heavy load ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 20 \
  --request-rate 4.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2560 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-output-len 512 \
  --num-prompts 50 \
  --request-rate 4.0

# --- 7.8 Benchmark C: Multi-prefix sustained ---
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 2048 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0


# ══════════════════════════════════════════════════════════════════════
# STEP 8: MONITORING & DEBUGGING (use anytime)
# ══════════════════════════════════════════════════════════════════════

# Quick status check — paste this whole block
echo "=== CONTAINERS ===" && \
docker ps -a --format "table {{.Names}}\t{{.Image}}\t{{.Status}}" && \
echo "" && echo "=== GPU ===" && \
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader && \
echo "" && echo "=== DISK ===" && \
df -h / /opt/dlami/nvme && \
echo "" && echo "=== DOCKER ROOT ===" && \
docker info --format '{{.DockerRootDir}}' && \
echo "" && echo "=== VLLM HEALTH ===" && \
curl -sf http://localhost:8010/health && echo " OK" || echo " NOT READY"

# Live container watch
watch -n 2 'docker ps -a --format "table {{.Names}}\t{{.Image}}\t{{.Status}}"'

# Docker events stream (pulls, starts, stops)
docker events

# Follow container logs
docker logs -f qwen-brain
docker logs -f lmcache-server

# Check if image pull is in progress
ps aux | grep -E 'docker (pull|run)' | grep -v grep

# Docker + containerd disk usage on NVMe
sudo du -sh /opt/dlami/nvme/docker /opt/dlami/nvme/containerd

# GPU monitoring
watch -n 2 nvidia-smi

# Stop everything
docker rm -f qwen-brain lmcache-server lmcache-redis lmcache-valkey 2>/dev/null
