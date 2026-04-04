#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
# MULTI-NODE REDIS BENCHMARK — Proving distributed KV cache value
#
# OBJECTIVE:
#   Demonstrate that a shared Redis cache eliminates redundant prefix
#   computation across GPU nodes, accelerates cold-start, and directly
#   maps to real-world multi-tenant, load-balanced LLM deployments.
#
# ARCHITECTURE:
#
#   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
#   │  GPU Node A  │     │  GPU Node B  │     │ Redis Node   │
#   │  g6.xlarge   │     │  g6.xlarge   │     │ t3.large     │
#   │  L4 24GB     │     │  L4 24GB     │     │ 8GB RAM      │
#   │              │     │              │     │              │
#   │  vLLM +      │────▶│  vLLM +      │────▶│  Redis 7     │
#   │  LMCache     │     │  LMCache     │     │  maxmem 4GB  │
#   │  L1: 5GB CPU │     │  L1: 5GB CPU │     │              │
#   └──────┬───────┘     └──────┬───────┘     └──────────────┘
#          │                    │                     ▲
#          └────────────────────┴─────────────────────┘
#                     same VPC, same AZ
#
# REAL-WORLD SCENARIO THIS SIMULATES:
#   A SaaS platform with 6 enterprise customers. Each customer has a
#   unique system prompt (~2048 tokens). User traffic is load-balanced
#   across 2 GPU nodes. Without Redis, both nodes must independently
#   compute every customer's prefix KV — wasting GPU cycles. With Redis,
#   whichever node computes a prefix first shares it with the other.
#
# WHAT WE'LL PROVE:
#   Phase 1 — Baseline: Both GPUs compute all 6 prefixes independently.
#             Each node pays the full cold-start cost (~300ms/prefix).
#   Phase 2 — GPU-A warms Redis: Computes all 6 prefixes, stores KV in
#             Redis. Measures warm-node TTFT as reference.
#   Phase 3 — GPU-B benefits from Redis: Runs same workload but fetches
#             prefix KV from Redis instead of recomputing. Should match
#             GPU-A's warm performance despite never seeing these prefixes.
#
# EXPECTED RESULTS (from single-node benchmarks):
#   Baseline cold TTFT (6 prefixes): ~2000ms mean, ~2700ms P99
#   Baseline warm TTFT:              ~377ms mean, ~1023ms P99
#   Redis-warm GPU-B TTFT:           ~300–400ms mean (fetched, not computed)
#
# BENCHMARK WORKLOAD (same as single-node Benchmark C, rate 2.0):
#   prefix_repetition: 6 prefixes × 2048 tok, suffix 128, output 512
#   --temperature 0 for reproducibility
#   --request-rate 2.0 (realistic sustained multi-tenant traffic)
#
# PREREQUISITES:
#   - 3 EC2 instances in the SAME VPC, SAME AZ
#   - Security group allowing: port 6379 (Redis) + port 8010 (vLLM health)
#     between all 3 instances
#   - SSH key accessible for all 3 instances
#   - NVMe setup on GPU nodes (Step 1 from manual_commands.sh)
# ══════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────────
# VARIABLES — paste in EVERY SSH session on EVERY instance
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
export REDIS_PORT=6379
export L1_SIZE=5
export LMCACHE_VLLM_IMAGE="lmcache/vllm-openai:v0.4.2"
export VLLM_IMAGE="lmcache/vllm-openai:v0.4.2"

# *** FILL THESE IN WITH YOUR ACTUAL PRIVATE IPs (or set in .env) ***
export REDIS_HOST="${REDIS_HOST:?Set REDIS_HOST in .env}"


# ══════════════════════════════════════════════════════════════════════
# STEP 0: INFRASTRUCTURE SETUP
# ══════════════════════════════════════════════════════════════════════
#
# Launch 3 EC2 instances in the SAME AZ (e.g., us-east-1a):
#
#   INSTANCE         TYPE        AMI                          PURPOSE
#   ─────────────────────────────────────────────────────────────────
#   gpu-node-a       g6.xlarge   Deep Learning AMI (Ubuntu)   vLLM + LMCache
#   gpu-node-b       g6.xlarge   Deep Learning AMI (Ubuntu)   vLLM + LMCache
#   redis-node       t3.large    Ubuntu 24.04 LTS             Redis server
#
#   Security group: allow TCP 6379 and 8010 between all 3 instance IPs.
#   All must share the same key pair for SSH access.
#
#   Cost estimate:
#     2× g6.xlarge:  $0.80/hr × 2 = $1.60/hr
#     1× t3.large:   $0.08/hr
#     Total:         ~$1.70/hr for the full test (~$4 for a 2-hour session)


# ══════════════════════════════════════════════════════════════════════
# STEP 1: SETUP — REDIS NODE (run on redis-node)
# ══════════════════════════════════════════════════════════════════════
#
# SSH into the Redis instance:
#   ssh -i "skrgpuuseast.pem" ubuntu@<redis-node-public-ip>

# 1a. Install Docker (if not pre-installed)
sudo apt-get update && sudo apt-get install -y docker.io
sudo systemctl start docker
sudo usermod -aG docker ubuntu
# Log out and back in, or run: newgrp docker

# 1b. Pull and start Redis
sudo docker pull redis:7-alpine

sudo docker run -d --name lmcache-redis \
  --network host \
  redis:7-alpine \
  redis-server \
  --bind 0.0.0.0 \
  --protected-mode no \
  --maxmemory 6gb \
  --maxmemory-policy allkeys-lru \
  --save "" \
  --appendonly no

# 1c. Verify Redis is running and accessible
sleep 2
sudo docker exec lmcache-redis redis-cli ping
# Expected: PONG

sudo docker exec lmcache-redis redis-cli info memory | grep used_memory_human
# Expected: ~850K (nearly empty)

echo "Redis is ready at $(hostname -I | awk '{print $1}'):6379"
# *** Note this IP — it's your REDIS_HOST ***


# ══════════════════════════════════════════════════════════════════════
# STEP 2: SETUP — GPU NODES (run on BOTH gpu-node-a and gpu-node-b)
# ══════════════════════════════════════════════════════════════════════
#
# SSH into each GPU instance:
#   ssh -i "skrgpuuseast.pem" ubuntu@<gpu-node-a-public-ip>
#   ssh -i "skrgpuuseast.pem" ubuntu@<gpu-node-b-public-ip>
#
# Run ALL commands in this section on BOTH GPU nodes.

# 2a. One-time NVMe + Docker setup (same as manual_commands.sh Step 1)
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sleep 2

sudo mkdir -p /opt/dlami/nvme/docker
sudo python3 -c "
import json, os
path = '/etc/docker/daemon.json'
d = json.load(open(path)) if os.path.exists(path) else {}
d['data-root'] = '/opt/dlami/nvme/docker'
with open(path, 'w') as f: json.dump(d, f, indent=2)
"
sudo systemctl restart docker
sleep 3

mkdir -p /opt/dlami/nvme/huggingface

# 2b. Pull images
docker pull lmcache/vllm-openai:v0.4.2

# 2c. Verify GPU and connectivity to Redis
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Expected: NVIDIA L4, 23034 MiB

# Test Redis connectivity (install redis-tools if needed)
sudo apt-get install -y redis-tools 2>/dev/null
redis-cli -h ${REDIS_HOST} -p ${REDIS_PORT} ping
# Expected: PONG
# If this fails: check security group allows port 6379 from this instance


# ══════════════════════════════════════════════════════════════════════
# PHASE 1: BASELINE — Both GPUs independently, NO Redis
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: Establish cold-start and warm TTFT on each GPU without any
# external cache. Both nodes compute every prefix from scratch.
#
# Real-world equivalent: Two vLLM instances behind a load balancer,
# no shared state. Each node maintains its own APC independently.
# When customer-3's request hits node-B for the first time, node-B
# must recompute customer-3's 2048-token system prompt even though
# node-A already computed it.
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE A
# ═══════════════════════════════════════

# --- 1a. Start clean vLLM (no LMCache) on GPU-A ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc=host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -e HF_TOKEN=${HF_TOKEN} \
  -e TMPDIR=/tmp \
  ${VLLM_IMAGE} \
  --model ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager

docker logs -f qwen-brain
# Wait for "Application startup complete", then Ctrl+C

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 1b. Baseline COLD (GPU-A): All 6 prefixes computed from scratch ---
# This measures worst-case TTFT — the cost Redis will eliminate.
echo "=== PHASE 1: GPU-A BASELINE COLD ==="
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

# RECORD: TTFT Mean, P99, GPU KV peak
# Expected: TTFT ~2000ms mean (cold prefixes being computed)

# --- 1c. Baseline WARM (GPU-A): APC now has all 6 prefixes ---
echo "=== PHASE 1: GPU-A BASELINE WARM ==="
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

# RECORD: TTFT Mean, P99, GPU KV peak
# Expected: TTFT ~377ms mean (from single-node Benchmark C data)
# This is the "ideal warm" — it's as good as baseline can get.

docker rm -f qwen-brain 2>/dev/null

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE B (in parallel or after)
# ═══════════════════════════════════════

# --- 1d. Repeat the same baseline on GPU-B ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc=host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -e HF_TOKEN=${HF_TOKEN} \
  -e TMPDIR=/tmp \
  ${VLLM_IMAGE} \
  --model ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager

docker logs -f qwen-brain
curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

echo "=== PHASE 1: GPU-B BASELINE COLD ==="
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

# RECORD: TTFT Mean, P99 — should be similar to GPU-A cold (~2000ms)
# This proves: without Redis, EVERY node pays the same cold-start cost.

docker rm -f qwen-brain 2>/dev/null


# ══════════════════════════════════════════════════════════════════════
# PHASE 2: GPU-A WARMS REDIS — Compute prefixes and store to Redis
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: GPU-A computes all 6 prefixes and pushes their KV to Redis.
# After this phase, Redis holds ~1.7 GB of prefix KV data that any
# other GPU node can fetch.
#
# Real-world equivalent: The first vLLM node goes live, serves early
# traffic for all 6 customers, and populates the shared Redis cache.
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ FIRST: Flush Redis (on Redis node or from any node with redis-cli)
# ═══════════════════════════════════════
redis-cli -h ${REDIS_HOST} -p ${REDIS_PORT} FLUSHALL
redis-cli -h ${REDIS_HOST} -p ${REDIS_PORT} info memory | grep used_memory_human
# Expected: ~850K (empty)

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE A
# ═══════════════════════════════════════

# --- 2a. Create LMCache config pointing to Redis ---
mkdir -p /tmp/lmcache_redis_config
cat > /tmp/lmcache_redis_config/config.yaml <<YAML
chunk_size: 32
local_cpu: true
max_local_cpu_size: ${L1_SIZE}.0
remote_url: "resp://${REDIS_HOST}:${REDIS_PORT}"
remote_serde: "naive"
YAML

cat /tmp/lmcache_redis_config/config.yaml
# Verify the Redis URL shows the correct IP, not a placeholder

# --- 2b. Start vLLM + LMCache on GPU-A ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -v /tmp/lmcache_redis_config:/etc/lmcache:ro \
  -e HF_TOKEN=${HF_TOKEN} \
  -e LMCACHE_CONFIG_FILE=/etc/lmcache/config.yaml \
  -e LMCACHE_USE_EXPERIMENTAL=True \
  -e PYTHONHASHSEED=0 \
  -e TMPDIR=/tmp \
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
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f qwen-brain
# Wait for "Application startup complete"

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 2c. Warmup: GPU-A computes 6 prefixes, stores KV to L1 + Redis ---
echo "=== PHASE 2: GPU-A WARMING REDIS ==="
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

# RECORD: TTFT Mean, P99 (should be ~2000ms — cold compute + Redis store overhead)

# --- 2d. Check Redis is populated ---
redis-cli -h ${REDIS_HOST} -p ${REDIS_PORT} info memory | grep used_memory_human
# Expected: 500MB–2GB (6 prefixes × 2048 tokens × ~144 KB/token ≈ 1.7 GB)
redis-cli -h ${REDIS_HOST} -p ${REDIS_PORT} dbsize
# Expected: hundreds of keys (256-token chunks)

# --- 2e. Measured: GPU-A warm performance with L1 + Redis ---
echo "=== PHASE 2: GPU-A WARM (L1 + Redis) ==="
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

# RECORD: TTFT Mean, P99, GPU KV peak, external prefix cache hit rate
# This is GPU-A's steady-state with local L1 + Redis.


# ══════════════════════════════════════════════════════════════════════
# PHASE 3: GPU-B BENEFITS FROM REDIS — Fetch instead of recompute
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: GPU-B has NEVER seen any of the 6 prefixes. Its APC is empty.
# But Redis is warm from Phase 2. GPU-B should fetch prefix KV from Redis
# and achieve warm-like TTFT immediately.
#
# Real-world equivalent: A second vLLM node comes online (scaling event).
# Without Redis, it would need to serve ~6 cold requests (one per customer)
# before reaching peak performance — each cold request suffers ~2000ms TTFT.
# With Redis, every request from the first second gets warm-cache TTFT.
#
# THIS IS THE KEY COMPARISON:
#   Phase 1d (GPU-B cold, no Redis):  ~2000ms TTFT — recomputing everything
#   Phase 3  (GPU-B cold, WITH Redis): ~300-400ms TTFT — fetched from Redis
#   Improvement: ~80% TTFT reduction on a brand-new node
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE B
# ═══════════════════════════════════════

# --- 3a. Create LMCache config pointing to SAME Redis ---
mkdir -p /tmp/lmcache_redis_config
cat > /tmp/lmcache_redis_config/config.yaml <<YAML
chunk_size: 32
local_cpu: true
max_local_cpu_size: ${L1_SIZE}.0
remote_url: "resp://${REDIS_HOST}:${REDIS_PORT}"
remote_serde: "naive"
YAML

# --- 3b. Start vLLM + LMCache on GPU-B (fresh, cold APC) ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -v /tmp/lmcache_redis_config:/etc/lmcache:ro \
  -e HF_TOKEN=${HF_TOKEN} \
  -e LMCACHE_CONFIG_FILE=/etc/lmcache/config.yaml \
  -e LMCACHE_USE_EXPERIMENTAL=True \
  -e PYTHONHASHSEED=0 \
  -e TMPDIR=/tmp \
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
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f qwen-brain
# Wait for "Application startup complete"

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 3c. THE KEY TEST: GPU-B serves 6 prefixes it has never computed ---
# No warmup run! Go straight to the measured benchmark.
# GPU-B's APC is completely empty. It must fetch everything from Redis.
echo "=== PHASE 3: GPU-B COLD NODE, WARM REDIS ==="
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

# RECORD: TTFT Mean, P99, GPU KV peak, external prefix cache hit rate
#
# EXPECTED:
#   - TTFT should be MUCH lower than Phase 1 cold (~2000ms)
#   - Should be close to Phase 2e warm (~300-400ms)
#   - External prefix cache hit rate should be HIGH (fetched from Redis)
#   - First few requests may be slightly slower (Redis fetch latency ~30-50ms)
#     but still 5-10x faster than recomputation (~300ms)

# --- 3d. Run again to measure fully-warm GPU-B (L1 now populated too) ---
echo "=== PHASE 3: GPU-B FULLY WARM (L1 + Redis) ==="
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

# RECORD: TTFT Mean, P99 — should be similar to Phase 2e (both nodes
# now fully warm with L1 + Redis).


# ══════════════════════════════════════════════════════════════════════
# PHASE 4: RECORD RESULTS
# ══════════════════════════════════════════════════════════════════════
#
# See results/multi_node_redis_results.txt for full benchmark results.
#


# ══════════════════════════════════════════════════════════════════════
# PHASE 5: CLEANUP
# ══════════════════════════════════════════════════════════════════════

# On GPU-A:
docker rm -f qwen-brain 2>/dev/null

# On GPU-B:
docker rm -f qwen-brain 2>/dev/null

# On Redis node:
docker rm -f lmcache-redis 2>/dev/null

# Terminate EC2 instances when done to stop charges.


# ══════════════════════════════════════════════════════════════════════
# REAL-WORLD MAPPING
# ══════════════════════════════════════════════════════════════════════
#
# What this benchmark simulates and what to tell a customer:
#
# SCENARIO: "NovaCorp runs a SaaS platform with 6 enterprise clients.
# Each client has a custom AI assistant with a unique 2,000-token system
# prompt. Traffic is load-balanced across 2 GPU nodes."
#
# WITHOUT REDIS:
#   - Each GPU node independently computes every client's system prompt
#   - When client-3 first hits node-B, that request waits ~2 seconds
#     for prefix computation even though node-A already did it
#   - After a node restart (deploy, crash, spot reclaim), ALL clients
#     experience ~2s latency spikes until the node warms up
#   - At 6 clients × 2 nodes = 12 prefix computations required
#     (6 redundant)
#
# WITH REDIS ($0.08/hr — a t3.large):
#   - First node computes each prefix once, stores KV in Redis (~1.7 GB)
#   - Second node fetches prefix KV in ~30-50ms instead of recomputing
#     in ~300ms — clients see 300ms TTFT instead of 2000ms
#   - Node restarts recover in seconds (fetch from Redis) not minutes
#   - Total prefix computations: 6 (zero redundant)
#   - P99 TTFT improvement: 55-80% depending on traffic pattern
#
# COST ANALYSIS:
#   Redis instance:              $0.08/hr = $58/month
#   GPU time saved per hour:     ~270ms × (cross-node miss rate × req/s)
#   At 2 req/s, 30% cross-node:  270ms × 0.6 = 162ms GPU/s = 583s GPU/hr
#   GPU cost (L4):               $0.80/hr
#   GPU time value saved:        583s / 3600s × $0.80 = $0.13/hr = $95/month
#   NET SAVINGS:                 $95 - $58 = $37/month + better latency
#
# WHEN TO SCALE BEYOND 2 NODES:
#   The savings scale linearly with node count:
#   - 4 nodes: 3 out of 4 fetch instead of compute → 3× the savings
#   - 8 nodes: 7 out of 8 fetch → 7× the savings
#   - The more nodes you have, the more Redis pays for itself
#
# WHEN TO USE AEROSPIKE INSTEAD OF REDIS:
#   - When total prefix KV exceeds 32 GB (Aerospike uses SSD, not just RAM)
#   - When you have 25+ tenants with 3000+ token prompts
#   - When prefix churn is high (RAG workloads with diverse contexts)
#   - Aerospike on an i4i.large ($0.19/hr) can hold 400+ GB on NVMe
#     vs Redis needing a $2/hr instance for the same capacity
