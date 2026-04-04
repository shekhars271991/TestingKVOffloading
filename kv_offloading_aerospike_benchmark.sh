#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
# KV CACHE OFFLOADING BENCHMARK — AEROSPIKE
#
# OBJECTIVE:
#   Prove that external KV cache offloading with Aerospike provides
#   dramatic, ONGOING TTFT improvement when the prefix working set
#   exceeds GPU KV cache capacity. This isn't a one-time cold-start
#   benefit — it helps on every request for an evicted prefix.
#
# THE CORE PROBLEM:
#   An L4 GPU (24 GB) can cache KV for ~8 unique 8K-token prefixes.
#   A real multi-tenant platform has 20-100+ unique prefixes.
#   Without external cache: every request for an evicted prefix
#   recomputes from scratch (~3s TTFT for 8K tokens).
#   With Aerospike: evicted prefixes fetched via batch_read (~ms).
#
# WHY AEROSPIKE OVER REDIS:
#   Redis: all data in RAM
#     - 20 prefixes × 1.14 GB = 22.8 GB → needs 32 GB+ RAM instance
#     - r6i.xlarge (32 GB): $0.252/hr
#     - At 100 tenants (114 GB): r6i.4xlarge ($1.01/hr)
#
#   Aerospike HMA: indexes in RAM (~64 bytes/record), data on NVMe SSD
#     - 20 prefixes × 1.14 GB = 22.8 GB → fits on any NVMe instance
#     - i3en.xlarge (1.25 TB NVMe, 32 GB RAM, ~5 Gbps sust.): $0.452/hr
#     - At 100 tenants (114 GB): same i3en.xlarge ($0.452/hr)
#     - 78% cheaper at scale, comparable latency for large sequential reads
#
# WHY 20 PREFIXES MATTER:
#   With 3 prefixes (previous benchmark): all fit in GPU cache, Redis/AS
#   only helps at cold start — a one-time benefit.
#   With 20 prefixes: GPU holds ~8, L1 CPU RAM holds ~4 more.
#   The remaining 8 prefixes ONLY exist in Aerospike. Every time any
#   of those 8 is requested, Aerospike saves a 3-second recompute.
#   This is ONGOING, CONTINUOUS value — not just cold start.
#
# ARCHITECTURE:
#
#   ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
#   │  GPU Node A       │    │  GPU Node B       │    │ Aerospike Node   │
#   │  g6.4xlarge       │    │  g6.4xlarge       │    │ i3en.xlarge      │
#   │  L4 24GB          │    │  L4 24GB          │    │ 1.25 TB NVMe     │
#   │  16 vCPUs         │    │  16 vCPUs         │    │ 4 vCPUs, 32 GB   │
#   │  ~5 Gbps sust.    │    │  ~5 Gbps sust.    │    │ ~5 Gbps sust.    │
#   │                   │    │                   │    │                  │
#   │  vLLM + LMCache   │───▶│  vLLM + LMCache   │───▶│  Aerospike 8.1   │
#   │  L1: 5GB CPU RAM  │    │  L1: 5GB CPU RAM  │    │  HMA on NVMe     │
#   │                   │    │                   │    │  25 GB+ storage  │
#   │  GPU cache: ~8    │    │  GPU cache: ~8    │    │  All 20 prefixes │
#   │  L1 cache:  ~4    │    │  L1 cache:  ~4    │    │                  │
#   │  ─── total: ~12 ──│    │  ─── total: ~12 ──│    │                  │
#   │  8 prefixes need  │    │  8 prefixes need  │    │                  │
#   │  Aerospike!       │    │  Aerospike!       │    │                  │
#   └──────────────────┘    └──────────────────┘    └──────────────────┘
#
# CACHE HIERARCHY (per GPU node):
#   L0 — GPU KV cache:   ~10 GiB  → ~8 prefixes   (0ms, fastest)
#   L1 — CPU RAM:        5 GiB    → ~4 prefixes   (~100ms, fast)
#   L2 — Aerospike:      25+ GiB  → ALL 20 prefixes (~200-500ms)
#   L3 — GPU recompute:  unlimited → 3000ms (what we're avoiding)
#
# REAL-WORLD SCENARIO:
#
#   "LegalAI" — A SaaS platform serving 20 law firm clients. Each firm
#   has a proprietary 8K-token legal knowledge base (case law, regulations,
#   contract templates, precedents) prepended as RAG context to every
#   attorney query. Traffic is load-balanced across GPU nodes.
#
#   Attorneys expect sub-second TTFT regardless of which firm's context
#   is needed. With only GPU caching, 40% of requests for less-frequent
#   firms hit cold prefixes and wait 3+ seconds. Aerospike eliminates
#   this by serving as a persistent L2 cache that never evicts.
#
# WHAT WE'LL PROVE:
#   Phase 1 — Baseline: GPU-B serves 20 prefixes with APC only.
#             GPU cache overflows, constant re-computation, high TTFT.
#   Phase 2 — GPU-A warms Aerospike: stores all 20 prefixes (~22.8 GB).
#   Phase 3 — GPU-B with Aerospike (cold start): dramatic TTFT improvement
#             as all 20 prefixes are fetched from AS instead of recomputed.
#   Phase 4 — Ongoing benefit: second run on GPU-B. GPU cache still can't
#             hold all 20, but L1 + Aerospike catch every miss.
#
# PREREQUISITES:
#   - 3 EC2 instances in the SAME VPC, SAME AZ
#   - Security group: TCP 3000 (Aerospike) + TCP 8010 (vLLM)
#   - Custom vLLM image built from lmc-aerospike-backend/
#   - HuggingFace token with access to Ministral-8B-Instruct-2410
#     (accept license at https://huggingface.co/mistralai/Ministral-8B-Instruct-2410)
#
# COST ESTIMATE:
#   2× g6.4xlarge:  $1.32/hr × 2 = $2.64/hr
#   1× i3en.xlarge: $0.452/hr     (~5 Gbps sustained + 1.25 TB NVMe)
#   Total:          ~$3.09/hr (~$6.20 for a 2-hour session)
#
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
export MODEL="mistralai/Ministral-8B-Instruct-2410"
export VLLM_PORT=8010
export HF_CACHE="/opt/dlami/nvme/huggingface"
export GPU_MEM_UTIL=0.92
export MAX_MODEL_LEN=16384
export AEROSPIKE_PORT=3000
export L1_SIZE=5
export AEROSPIKE_VLLM_IMAGE="vllm-aerospike:latest"
export VLLM_IMAGE="lmcache/vllm-openai:v0.4.2"

# Benchmark workload — 20 prefixes to overflow GPU cache
export PREFIX_LEN=8192
export SUFFIX_LEN=128
export OUTPUT_LEN=256
export NUM_PREFIXES=20
export NUM_PROMPTS_COLD=100
export NUM_PROMPTS_WARM=200
export REQUEST_RATE=2.0

# *** FILL THESE IN WITH YOUR ACTUAL PRIVATE IPs (or set in .env) ***
export AEROSPIKE_HOST="${AEROSPIKE_HOST:?Set AEROSPIKE_HOST in .env}"

# Per-prefix KV size: 8192 tokens × 144 KB/token = 1.14 GB
# (Ministral-8B: 36 layers × 8 KV heads × 128 dim × 2 bytes × 2 [K+V])
# Total for 20 prefixes: 20 × 1.14 GB = 22.8 GB
# GPU KV cache budget: ~10 GiB → fits ~8 prefixes
# L1 CPU RAM: 5 GB → fits ~4 prefixes
# Remaining 8 prefixes: ONLY in Aerospike


# ══════════════════════════════════════════════════════════════════════
# STEP 0: BUILD CUSTOM vLLM IMAGE (run on EACH GPU node)
# ══════════════════════════════════════════════════════════════════════

# 0a. Clone the repo (skip if already cloned)
cd ~
git clone https://github.com/shekhars271991/TestingKVOffloading.git 2>/dev/null || \
  (cd ~/TestingKVOffloading && git pull)

# 0b. Pull the base image first
docker pull lmcache/vllm-openai:v0.4.2

# 0c. Build the custom image with Aerospike plugin
cd ~/TestingKVOffloading/lmc-aerospike-backend
docker build -f Dockerfile.vllm-aerospike -t vllm-aerospike:latest .

# 0d. Verify the build succeeded
docker run --rm vllm-aerospike:latest python -c \
  "from lmc_aerospike_backend import AerospikeConnectorAdapter; print('Aerospike plugin OK')"


# ══════════════════════════════════════════════════════════════════════
# STEP 1: SETUP — AEROSPIKE NODE
# ══════════════════════════════════════════════════════════════════════
#
# SSH into the Aerospike instance:
#   ssh -i "your-key.pem" ubuntu@<aerospike-node-public-ip>

# 1a. Install Docker
sudo apt-get update && sudo apt-get install -y docker.io
sudo systemctl start docker
sudo usermod -aG docker ubuntu
# Log out and back in, or: newgrp docker

# 1b. Format and mount NVMe (i3en.xlarge has 1 × 1.25 TB NVMe at /dev/nvme1n1)
# Aerospike CE has a raw device size limit, so we use a file on the NVMe filesystem.
sudo mkfs.ext4 -F /dev/nvme1n1
sudo mkdir -p /mnt/aerospike
sudo mount /dev/nvme1n1 /mnt/aerospike

# 1c. Create Aerospike config
mkdir -p /tmp/aerospike_config
cat > /tmp/aerospike_config/aerospike.conf <<'ASCONF'
service {
    proto-fd-max 15000
    cluster-name lmcache-bench
}

logging {
    console {
        context any info
    }
}

network {
    service {
        address any
        port 3000
    }
    heartbeat {
        mode mesh
        port 3002
    }
    fabric {
        port 3001
    }
}

namespace lmcache {
    replication-factor 1
    default-ttl 0
    nsup-period 0
    stop-writes-sys-memory-pct 90

    # Each KV chunk is ~1.125 MB (8 tokens × 144 KB/token).
    # Fits within 1.5M max-record-size.
    max-record-size 1536K

    # File on NVMe filesystem — gets NVMe I/O performance while staying
    # within Aerospike CE storage limits. 30 GB fits 20 prefixes × 1.14 GB.
    storage-engine device {
        file /mnt/aerospike/lmcache.dat
        filesize 30G
        flush-size 128K
    }
}
ASCONF

# 1d. Pull and start Aerospike
# The CE 8.x entrypoint overwrites /etc/aerospike/aerospike.conf with defaults,
# so we mount our config at a different path and run asd directly.
sudo docker pull aerospike:ce-8.1.1.1_1

sudo docker run -d --name lmcache-aerospike \
  --network host \
  -v /tmp/aerospike_config/aerospike.conf:/opt/aerospike/etc/aerospike.conf:ro \
  -v /mnt/aerospike:/mnt/aerospike \
  --entrypoint asd \
  aerospike:ce-8.1.1.1_1 \
  --foreground --config-file /opt/aerospike/etc/aerospike.conf

# 1e. Verify Aerospike is running
sleep 5

sudo docker logs lmcache-aerospike 2>&1 | tail -3
# Expected: "service ready: soon there will be cake!"

sudo docker logs lmcache-aerospike 2>&1 | grep -E "namespace|device|max-record"
# Expected: namespace lmcache, file /mnt/aerospike/lmcache.dat, max-record-size 1536K

echo "Aerospike is ready at $(hostname -I | awk '{print $1}'):3000"
# *** Note this IP — it's your AEROSPIKE_HOST ***


# ══════════════════════════════════════════════════════════════════════
# STEP 2: SETUP — GPU NODES (run on BOTH gpu-node-a and gpu-node-b)
# ══════════════════════════════════════════════════════════════════════
#
# SSH into each GPU instance:
#   ssh -i "your-key.pem" ubuntu@<gpu-node-a-public-ip>
#   ssh -i "your-key.pem" ubuntu@<gpu-node-b-public-ip>

# 2a. One-time NVMe + Docker setup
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

# 2b. Build/pull images (if not already done in Step 0)
cd ~/TestingKVOffloading/lmc-aerospike-backend
git pull
docker build -f Dockerfile.vllm-aerospike -t vllm-aerospike:latest .
docker pull lmcache/vllm-openai:v0.4.2 # base image for baseline tests

# 2c. Verify GPU
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Expected: NVIDIA L4, 23034 MiB

# 2d. Test Aerospike connectivity
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v status
# Expected: ok


# ══════════════════════════════════════════════════════════════════════
# PHASE 1: BASELINE — 20 prefixes, NO external cache (APC only)
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: Show what happens when the prefix working set exceeds GPU
# KV cache. With 20 prefixes and ~8 GPU cache slots, roughly 60% of
# distinct-prefix requests hit evicted entries and pay full recompute.
#
# Real-world equivalent: LegalAI running with plain vLLM. When a
# less-frequent law firm's attorney sends a query, they wait 3+ seconds
# because their firm's knowledge base was evicted from GPU cache by
# more active firms.
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE B
# ═══════════════════════════════════════

# --- 1a. Start clean vLLM (no LMCache, no Aerospike) ---
docker rm -f ministral-brain 2>/dev/null

docker run -d --name ministral-brain \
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

docker logs -f ministral-brain
# Wait for "Application startup complete", then Ctrl+C

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 1b. Baseline COLD: 20 law firms × 8K prefix, 100 prompts ---
# First encounter of all 20 prefixes. GPU computes each from scratch.
# As later prefixes are computed, earlier ones get evicted from GPU cache.
echo "=== PHASE 1b: BASELINE COLD — 20 prefixes, APC only ==="
docker exec ministral-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len ${PREFIX_LEN} \
  --prefix-repetition-suffix-len ${SUFFIX_LEN} \
  --prefix-repetition-num-prefixes ${NUM_PREFIXES} \
  --prefix-repetition-output-len ${OUTPUT_LEN} \
  --num-prompts ${NUM_PROMPTS_COLD} \
  --request-rate ${REQUEST_RATE}

# RECORD: TTFT Mean, P99
# EXPECTED: High TTFT — many prefixes computed from scratch, some evicted
#   and recomputed. The first request per prefix pays ~3s. Subsequent
#   requests for the same prefix are fast IF it hasn't been evicted yet.

# --- 1c. Baseline WARM: APC has some prefixes, but NOT all 20 ---
# This is the key insight: even "warm", APC can only hold ~8 of 20 prefixes.
# Requests for the other 12 still pay full recompute cost.
echo "=== PHASE 1c: BASELINE WARM — 20 prefixes, APC only ==="
docker exec ministral-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len ${PREFIX_LEN} \
  --prefix-repetition-suffix-len ${SUFFIX_LEN} \
  --prefix-repetition-num-prefixes ${NUM_PREFIXES} \
  --prefix-repetition-output-len ${OUTPUT_LEN} \
  --num-prompts ${NUM_PROMPTS_WARM} \
  --request-rate ${REQUEST_RATE}

# RECORD: TTFT Mean, P99
# EXPECTED: TTFT still high for evicted prefixes. The "warm" state only
#   helps the ~8 prefixes currently in GPU cache. The other ~12 are cold.
#   Watch for: Prefix cache hit rate < 100% (evicted prefixes being recomputed)

docker rm -f ministral-brain 2>/dev/null


# ══════════════════════════════════════════════════════════════════════
# PHASE 2: GPU-A WARMS AEROSPIKE — Compute + store all 20 prefixes
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: GPU-A processes all 20 law firm knowledge bases and stores
# their KV cache to Aerospike (~22.8 GB total). After this phase,
# Aerospike holds every firm's context — a persistent shared L2 cache.
#
# Real-world equivalent: The first LegalAI GPU node goes live, serves
# initial traffic for all 20 firms, and populates the shared Aerospike
# cache. This is a one-time investment — subsequent nodes and restarts
# benefit immediately.
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ FIRST: Truncate Aerospike (from any node with tools container)
# ═══════════════════════════════════════
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'truncate:namespace=lmcache;set=kv_cache'

sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'namespace/lmcache'
# Check objects=0

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE A
# ═══════════════════════════════════════

# --- 2a. Create LMCache config pointing to Aerospike ---
mkdir -p /tmp/lmcache_aerospike_config
cat > /tmp/lmcache_aerospike_config/config.yaml <<YAML
chunk_size: 8
local_cpu: true
max_local_cpu_size: ${L1_SIZE}.0
remote_url: "aerospike://${AEROSPIKE_HOST}:${AEROSPIKE_PORT}/lmcache/kv_cache"
remote_serde: "naive"
remote_storage_plugins: ["aerospike"]
extra_config:
  remote_storage_plugin.aerospike.module_path: lmc_aerospike_backend.adapter
  remote_storage_plugin.aerospike.class_name: AerospikeConnectorAdapter
  aerospike_pool_size: 64
  save_chunk_meta: true
YAML

cat /tmp/lmcache_aerospike_config/config.yaml
# Verify: chunk_size=8, remote_url points to correct Aerospike IP
# chunk_size 8 → 8192/8 = 1024 chunks per prefix → ~1.125 MB per record (fits 1.5M)

# --- 2b. Start vLLM + LMCache + Aerospike on GPU-A ---
docker rm -f ministral-brain 2>/dev/null

docker run -d --name ministral-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -v /tmp/lmcache_aerospike_config:/etc/lmcache:ro \
  -e HF_TOKEN=${HF_TOKEN} \
  -e LMCACHE_CONFIG_FILE=/etc/lmcache/config.yaml \
  -e LMCACHE_USE_EXPERIMENTAL=True \
  -e PYTHONHASHSEED=0 \
  -e TMPDIR=/tmp \
  ${AEROSPIKE_VLLM_IMAGE} \
  ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager \
  --disable-log-stats \
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f ministral-brain
# Wait for "Application startup complete", then Ctrl+C
# Look for: "Aerospike connector initialized" in logs

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 2c. Warmup: GPU-A computes 20 prefixes, stores KV to Aerospike ---
echo "=== PHASE 2c: GPU-A WARMING AEROSPIKE — 20 prefixes ==="
docker exec ministral-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len ${PREFIX_LEN} \
  --prefix-repetition-suffix-len ${SUFFIX_LEN} \
  --prefix-repetition-num-prefixes ${NUM_PREFIXES} \
  --prefix-repetition-output-len ${OUTPUT_LEN} \
  --num-prompts ${NUM_PROMPTS_COLD} \
  --request-rate ${REQUEST_RATE}

# RECORD: TTFT Mean, P99

# --- 2d. Check Aerospike is populated ---
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'namespace/lmcache'
# Look for:
#   objects ~20480 (20 prefixes × 1024 chunks each)
#   used-bytes-disk ~22-24 GB
#   evicted_objects=0

# --- 2e. GPU-A steady state (L1 + Aerospike warm) ---
echo "=== PHASE 2e: GPU-A WARM — L1 + Aerospike, 20 prefixes ==="
docker exec ministral-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len ${PREFIX_LEN} \
  --prefix-repetition-suffix-len ${SUFFIX_LEN} \
  --prefix-repetition-num-prefixes ${NUM_PREFIXES} \
  --prefix-repetition-output-len ${OUTPUT_LEN} \
  --num-prompts ${NUM_PROMPTS_WARM} \
  --request-rate ${REQUEST_RATE}

# RECORD: TTFT Mean, P99, prefix cache hit rate, external prefix cache hit rate


# ══════════════════════════════════════════════════════════════════════
# PHASE 3: GPU-B WITH AEROSPIKE — Cold start, warm Aerospike
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: GPU-B has NEVER seen any prefix. APC and L1 are empty.
# But Aerospike holds all 20 prefixes from Phase 2. GPU-B fetches
# every prefix via batch_read instead of recomputing.
#
# This is THE KEY COMPARISON:
#   Phase 1b (cold, no Aerospike):  recompute every prefix → ~3s each
#   Phase 3c (cold, warm Aerospike): batch_read from AS → much faster
#
# Real-world equivalent: A second LegalAI GPU node comes online
# (autoscale, deployment, spot replacement). From its very first
# request, every law firm's knowledge base is available via Aerospike.
# No attorney waits 3 seconds for a cold prefix.
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE B
# ═══════════════════════════════════════

# --- 3a. Create LMCache config (same as GPU-A, SAME Aerospike) ---
mkdir -p /tmp/lmcache_aerospike_config
cat > /tmp/lmcache_aerospike_config/config.yaml <<YAML
chunk_size: 8
local_cpu: true
max_local_cpu_size: ${L1_SIZE}.0
remote_url: "aerospike://${AEROSPIKE_HOST}:${AEROSPIKE_PORT}/lmcache/kv_cache"
remote_serde: "naive"
remote_storage_plugins: ["aerospike"]
extra_config:
  remote_storage_plugin.aerospike.module_path: lmc_aerospike_backend.adapter
  remote_storage_plugin.aerospike.class_name: AerospikeConnectorAdapter
  aerospike_pool_size: 64
  save_chunk_meta: true
YAML

# --- 3b. Start fresh vLLM + LMCache on GPU-B ---
docker rm -f ministral-brain 2>/dev/null

docker run -d --name ministral-brain \
  --runtime=nvidia --gpus all --ipc host \
  --network host \
  -v ${HF_CACHE}:/root/.cache/huggingface \
  -v /tmp/lmcache_aerospike_config:/etc/lmcache:ro \
  -e HF_TOKEN=${HF_TOKEN} \
  -e LMCACHE_CONFIG_FILE=/etc/lmcache/config.yaml \
  -e LMCACHE_USE_EXPERIMENTAL=True \
  -e PYTHONHASHSEED=0 \
  -e TMPDIR=/tmp \
  ${AEROSPIKE_VLLM_IMAGE} \
  ${MODEL} \
  --port ${VLLM_PORT} \
  --gpu-memory-utilization ${GPU_MEM_UTIL} \
  --max-model-len ${MAX_MODEL_LEN} \
  --dtype bfloat16 \
  --enforce-eager \
  --trust-remote-code \
  --disable-hybrid-kv-cache-manager \
  --disable-log-stats \
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f ministral-brain
# Wait for "Application startup complete", then Ctrl+C

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 3c. THE KEY TEST: GPU-B cold, 20 prefixes from Aerospike ---
# GPU-B's APC and L1 are completely empty. Every prefix fetched from AS.
echo "=== PHASE 3c: GPU-B COLD — 20 prefixes from Aerospike ==="
docker exec ministral-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len ${PREFIX_LEN} \
  --prefix-repetition-suffix-len ${SUFFIX_LEN} \
  --prefix-repetition-num-prefixes ${NUM_PREFIXES} \
  --prefix-repetition-output-len ${OUTPUT_LEN} \
  --num-prompts ${NUM_PROMPTS_COLD} \
  --request-rate ${REQUEST_RATE}

# RECORD: TTFT Mean, P99, external prefix cache hit rate
#
# KEY METRICS FROM LOGS:
#   docker logs ministral-brain 2>&1 | grep -E "Retrieved|need to load|batch_read"
#
# EXPECTED:
#   - External prefix cache hit rate: ~99%+ (all 20 prefixes in Aerospike)
#   - TTFT Mean: significantly lower than Phase 1b
#   - Aerospike batch_read: 1024 records per prefix in one round trip
#
# *** COMPARISON — the headline number: ***
#   Phase 1b (no AS, cold):   [fill] ms mean TTFT
#   Phase 3c (AS, cold):      [fill] ms mean TTFT
#   Improvement:              [fill]x

# --- 3d. Check Aerospike stats ---
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'namespace/lmcache'
# Check evicted_objects=0


# ══════════════════════════════════════════════════════════════════════
# PHASE 4: ONGOING BENEFIT — GPU-B warm, 20 prefixes cycle through
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: Show that even after GPU-B has been running (L1 partially
# populated), Aerospike continues to provide value. With 20 prefixes
# and only ~12 fitting in GPU + L1, the remaining 8 are served from
# Aerospike on every access — an ongoing, continuous benefit.
#
# Real-world equivalent: LegalAI has been running for hours. Most
# frequent firms are in GPU/L1 cache, but less active firms' contexts
# are still served instantly via Aerospike instead of recomputed.
# ──────────────────────────────────────────────────────────────────────

echo "=== PHASE 4: GPU-B ONGOING — L1 + Aerospike, 20 prefixes ==="
docker exec ministral-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len ${PREFIX_LEN} \
  --prefix-repetition-suffix-len ${SUFFIX_LEN} \
  --prefix-repetition-num-prefixes ${NUM_PREFIXES} \
  --prefix-repetition-output-len ${OUTPUT_LEN} \
  --num-prompts ${NUM_PROMPTS_WARM} \
  --request-rate ${REQUEST_RATE}

# RECORD: TTFT Mean, P99, prefix cache hit rate, external prefix cache hit rate
#
# EXPECTED:
#   - TTFT should be consistently low across ALL 20 prefixes
#   - External prefix cache hit rate > 0% (Aerospike serving overflow prefixes)
#   - Compare to Phase 1c (warm baseline, no AS): Phase 1c will have higher
#     TTFT due to evicted prefixes being recomputed
#
# *** COMPARISON — ongoing benefit: ***
#   Phase 1c (warm, no AS): [fill] ms mean TTFT (evicted prefixes recomputed)
#   Phase 4  (warm, w/ AS): [fill] ms mean TTFT (evicted prefixes from AS)
#   Improvement:            [fill]x


# ══════════════════════════════════════════════════════════════════════
# PHASE 5: CLEANUP
# ══════════════════════════════════════════════════════════════════════

# On GPU-A:
docker rm -f ministral-brain 2>/dev/null

# On GPU-B:
docker rm -f ministral-brain 2>/dev/null

# On Aerospike node:
docker rm -f lmcache-aerospike 2>/dev/null

# Terminate EC2 instances when done to stop charges.


# ══════════════════════════════════════════════════════════════════════
# REAL-WORLD MAPPING — LegalAI Deployment
# ══════════════════════════════════════════════════════════════════════
#
# SCENARIO: "LegalAI serves 20 law firm clients through a load-balanced
# fleet of GPU nodes. Each firm has an 8K-token proprietary knowledge
# base (case law, regulations, contract templates) prepended as RAG
# context to every attorney query."
#
# PRODUCTION DEPLOYMENT:
#   - 4× g6.4xlarge GPU nodes behind an ALB (~5 Gbps sustained each)
#   - 1× i3en.xlarge running Aerospike HMA (1.25 TB NVMe, ~5 Gbps sustained)
#   - 20 firm knowledge bases × 8K tokens × 144 KB = 22.8 GB in Aerospike
#   - At 100 firms: 114 GB — still fits on i3en.xlarge, same $0.452/hr
#
# WITHOUT AEROSPIKE (APC only):
#   - Each GPU holds ~8 of 20 firm prefixes in KV cache
#   - Remaining 12 firms get 3s TTFT on every request (constant recompute)
#   - 60% of distinct-firm requests are cold → unacceptable for attorneys
#   - GPU waste: 12 firms × 3s × requests/hour = massive redundant compute
#   - Every restart/deploy: ALL 20 firms cold again
#
# WITH AEROSPIKE ($0.452/hr):
#   - All 20 firms' KV stored in Aerospike (22.8 GB on NVMe)
#   - GPU miss → L1 hit (~100ms) or Aerospike hit (~200-500ms)
#   - ZERO 3-second recomputes for any firm, ever
#   - New node warm in seconds (batch_read all 20 prefixes)
#   - Node restarts: L1 lost but Aerospike persists → instant recovery
#
# COST ANALYSIS:
#   Aerospike instance (i3en.xlarge): $0.452/hr × 730hr = $330/month
#   vs Redis (r6i.xlarge, 32 GB):     $0.252/hr × 730hr = $184/month
#   vs Redis at 100 firms (r6i.4xlarge): $1.01/hr = $737/month
#   Aerospike at 100 firms (same i3en.xlarge): $330/month (55% cheaper)
#
# SCALING:
#   20 firms  → 22.8 GB  → i3en.xlarge ($0.452/hr)  1.25 TB capacity
#   50 firms  → 57 GB    → i3en.xlarge ($0.452/hr)  still fits!
#   100 firms → 114 GB   → i3en.xlarge ($0.452/hr)  still fits!
#   500 firms → 570 GB   → i3en.xlarge ($0.452/hr)  46% of 1.25 TB NVMe
#   1000 firms→ 1.14 TB  → i3en.xlarge ($0.452/hr)  91% — one instance!
#
# COMPARISON TABLE:
#   ──────────────────────────────────────────────────────────────────
#   Tenants   Aerospike (NVMe)         Redis (RAM)          Savings
#   ──────────────────────────────────────────────────────────────────
#   20        i3en.xlarge  $330/mo     r6i.xlarge  $184/mo   -79%*
#   50        i3en.xlarge  $330/mo     r6i.2xlarge $367/mo   10%
#   100       i3en.xlarge  $330/mo     r6i.4xlarge $737/mo   55%
#   300       i3en.xlarge  $330/mo     r6i.12xlarge $2.2K/mo 85%
#   1000      i3en.xlarge  $330/mo     cluster needed         —
#   ──────────────────────────────────────────────────────────────────
#   * At 20 tenants, Redis is cheaper on RAM alone. Aerospike's value
#     is in scaling: same instance handles 20 to 1000 tenants.
#
# WHY i3en.xlarge FOR AEROSPIKE:
#   - ~5 Gbps sustained network: matches g6.4xlarge GPU nodes, no bottleneck
#   - 1.25 TB NVMe SSD: holds up to 1000 tenants on a single instance
#   - 4 vCPUs, 32 GB RAM: adequate for batch_read workloads + indexes
#   - $0.452/hr: cost stays flat as tenant count grows (NVMe scales cheaply)
#   - HMA: data on SSD (cheap), indexes in RAM (fast lookups)
