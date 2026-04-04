#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
# MULTI-NODE AEROSPIKE BENCHMARK — Proving distributed KV cache at scale
#
# OBJECTIVE:
#   Demonstrate that a shared Aerospike cache eliminates redundant prefix
#   computation across GPU nodes, accelerates cold-start, and scales to
#   capacity levels that exceed what Redis can practically hold in RAM.
#
# ARCHITECTURE:
#
#   ┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
#   │  GPU Node A  │     │  GPU Node B  │     │ Aerospike Node   │
#   │  g6.xlarge   │     │  g6.xlarge   │     │ (your choice)    │
#   │  L4 24GB     │     │  L4 24GB     │     │                  │
#   │              │     │              │     │  Aerospike 7.2   │
#   │  vLLM +      │────▶│  vLLM +      │────▶│  HMA / memory    │
#   │  LMCache     │     │  LMCache     │     │                  │
#   │  L1: 5GB CPU │     │  L1: 5GB CPU │     │                  │
#   └──────┬───────┘     └──────┬───────┘     └──────────────────┘
#          │                    │                     ▲
#          └────────────────────┴─────────────────────┘
#                     same VPC, same AZ
#
# KEY DIFFERENCES FROM REDIS BENCHMARK:
#   - 8192-token prefix lengths (vs 2048) for measurable GPU impact
#   - Aerospike replaces Redis as the distributed KV store
#   - Custom vLLM image with lmc-aerospike-backend plugin
#   - Phase 4: 25-tenant capacity test (beyond single Redis node)
#   - Aerospike uses 20-byte digest keys (vs full string keys in Redis)
#   - Native batch_read/batch_write for bulk operations
#
# WHAT WE'LL PROVE:
#   Phase 1 — Baseline: Both GPUs compute all 6 prefixes independently.
#   Phase 2 — GPU-A warms Aerospike: Computes prefixes, stores KV.
#   Phase 3 — GPU-B benefits from Aerospike: Fetches instead of recomputes.
#   Phase 4 — Scale beyond Redis: 25 tenants × 8192 tokens ≈ 28 GB KV.
#
# PREREQUISITES:
#   - 3 EC2 instances in the SAME VPC, SAME AZ
#   - Security group allowing: port 3000 (Aerospike) + port 8010 (vLLM)
#     between all 3 instances
#   - SSH key accessible for all 3 instances
#   - NVMe setup on GPU nodes (Step 1 from manual_commands.sh)
#   - Custom vLLM image built from lmc-aerospike-backend/Dockerfile.vllm-aerospike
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
export MAX_MODEL_LEN=16384
export AEROSPIKE_PORT=3000
export L1_SIZE=5
export AEROSPIKE_VLLM_IMAGE="vllm-aerospike:latest"
export VLLM_IMAGE="lmcache/vllm-openai:v0.4.2"

# *** FILL THESE IN WITH YOUR ACTUAL PRIVATE IPs (or set in .env) ***
export AEROSPIKE_HOST="${AEROSPIKE_HOST:?Set AEROSPIKE_HOST in .env}"


# ══════════════════════════════════════════════════════════════════════
# STEP 0: BUILD CUSTOM vLLM IMAGE (run once, on any machine with Docker)
# ══════════════════════════════════════════════════════════════════════
#
# From the repo root:
#   cd lmc-aerospike-backend
#   docker build -f Dockerfile.vllm-aerospike -t vllm-aerospike:latest .
#
# Then push to your registry or docker save/load to GPU nodes:
#   docker save vllm-aerospike:latest | gzip > vllm-aerospike.tar.gz
#   # On each GPU node:
#   docker load < vllm-aerospike.tar.gz


# ══════════════════════════════════════════════════════════════════════
# STEP 1: SETUP — AEROSPIKE NODE (run on aerospike-node)
# ══════════════════════════════════════════════════════════════════════
#
# SSH into the Aerospike instance:
#   ssh -i "skrgpuuseast.pem" ubuntu@<aerospike-node-public-ip>

# 1a. Install Docker (if not pre-installed)
sudo apt-get update && sudo apt-get install -y docker.io
sudo systemctl start docker
sudo usermod -aG docker ubuntu
# Log out and back in, or run: newgrp docker

# 1b. Create Aerospike config for the lmcache namespace
mkdir -p /tmp/aerospike_config
cat > /tmp/aerospike_config/aerospike.conf <<'ASCONF'
service {
    proto-fd-max 15000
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

    # HMA: index in memory, data on device
    # Adjust storage-engine based on your instance type:
    #   - For memory-only (t3/r6i): use "storage-engine memory"
    #   - For HMA with NVMe (i4i): use "storage-engine device" with device path
    storage-engine memory {
        data-size 4G
    }
}
ASCONF

# 1c. Pull and start Aerospike
sudo docker pull aerospike/aerospike-server:7.2

sudo docker run -d --name lmcache-aerospike \
  --network host \
  -v /tmp/aerospike_config/aerospike.conf:/etc/aerospike/aerospike.conf:ro \
  aerospike/aerospike-server:7.2

# 1d. Verify Aerospike is running
sleep 5

sudo docker exec lmcache-aerospike asinfo -v status
# Expected: ok

sudo docker exec lmcache-aerospike asinfo -v 'namespace/lmcache'
# Look for: objects=0 (empty namespace)

echo "Aerospike is ready at $(hostname -I | awk '{print $1}'):3000"
# *** Note this IP — it's your AEROSPIKE_HOST ***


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

# 2b. Load the custom vLLM image with Aerospike plugin
# (either pull from registry or docker load from tarball)
docker load < vllm-aerospike.tar.gz
# Or: docker pull <your-registry>/vllm-aerospike:latest

# Also pull base image for baseline tests
docker pull lmcache/vllm-openai:v0.4.2

# 2c. Verify GPU
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Expected: NVIDIA L4, 23034 MiB

# 2d. Test Aerospike connectivity
# Install Aerospike tools (for monitoring)
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v status
# Expected: ok
# If this fails: check security group allows port 3000 from this instance


# ══════════════════════════════════════════════════════════════════════
# PHASE 1: BASELINE — Both GPUs independently, NO Aerospike
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: Establish cold-start and warm TTFT on each GPU without any
# external cache. Both nodes compute every prefix from scratch.
# Uses 8192-token prefix lengths for measurable GPU impact.
#
# Real-world equivalent: Two vLLM instances behind a load balancer,
# no shared state. Each node maintains its own APC independently.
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
echo "=== PHASE 1: GPU-A BASELINE COLD ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99, GPU KV peak
# Expected: High TTFT due to 8192-token prefix computation

# --- 1c. Baseline WARM (GPU-A): APC now has all 6 prefixes ---
echo "=== PHASE 1: GPU-A BASELINE WARM ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99, GPU KV peak
# This is the "ideal warm" baseline.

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
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99 — should be similar to GPU-A cold
# This proves: without Aerospike, EVERY node pays the same cold-start cost.

docker rm -f qwen-brain 2>/dev/null


# ══════════════════════════════════════════════════════════════════════
# PHASE 2: GPU-A WARMS AEROSPIKE — Compute prefixes and store
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: GPU-A computes all 6 prefixes at 8192 tokens and pushes
# their KV to Aerospike. After this phase, Aerospike holds the prefix
# KV data that any other GPU node can fetch via batch_read.
#
# Real-world equivalent: The first vLLM node goes live, serves early
# traffic for all 6 customers, and populates the shared Aerospike cache.
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ FIRST: Truncate Aerospike (from any node)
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
chunk_size: 32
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
# Verify the Aerospike URL shows the correct IP

# --- 2b. Start vLLM + LMCache on GPU-A ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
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
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f qwen-brain
# Wait for "Application startup complete"
# Look for: "Aerospike connector initialized" in logs

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 2c. Warmup: GPU-A computes 6 prefixes, stores KV to L1 + Aerospike ---
echo "=== PHASE 2: GPU-A WARMING AEROSPIKE ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 30 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99 (cold compute + Aerospike store overhead)

# --- 2d. Check Aerospike is populated ---
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'namespace/lmcache'
# Look for: objects=<hundreds> (6 prefixes × 256 chunks/prefix = ~1536 records)
# Look for: used-bytes-memory (should show significant data stored)

# --- 2e. Measured: GPU-A warm performance with L1 + Aerospike ---
echo "=== PHASE 2: GPU-A WARM (L1 + Aerospike) ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99, GPU KV peak, external prefix cache hit rate
# This is GPU-A's steady-state with local L1 + Aerospike.


# ══════════════════════════════════════════════════════════════════════
# PHASE 3: GPU-B BENEFITS FROM AEROSPIKE — Fetch instead of recompute
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: GPU-B has NEVER seen any of the 6 prefixes. Its APC is empty.
# But Aerospike is warm from Phase 2. GPU-B should fetch prefix KV from
# Aerospike using batch_read and achieve warm-like TTFT immediately.
#
# Real-world equivalent: A second vLLM node comes online (scaling event).
# Without Aerospike, it would need to serve ~6 cold requests.
# With Aerospike, every request from the first second gets warm TTFT.
#
# THIS IS THE KEY COMPARISON:
#   Phase 1d (GPU-B cold, no Aerospike): High TTFT — recomputing everything
#   Phase 3  (GPU-B cold, WITH Aerospike): Low TTFT — batch_read from Aerospike
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE B
# ═══════════════════════════════════════

# --- 3a. Create LMCache config pointing to SAME Aerospike ---
mkdir -p /tmp/lmcache_aerospike_config
cat > /tmp/lmcache_aerospike_config/config.yaml <<YAML
chunk_size: 32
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

# --- 3b. Start vLLM + LMCache on GPU-B (fresh, cold APC) ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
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
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f qwen-brain
# Wait for "Application startup complete"

curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 3c. THE KEY TEST: GPU-B serves 6 prefixes it has never computed ---
# No warmup run! Go straight to the measured benchmark.
# GPU-B's APC is completely empty. It must fetch everything from Aerospike
# using batch_read (single network round trip per prefix).
echo "=== PHASE 3: GPU-B COLD NODE, WARM AEROSPIKE ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99, GPU KV peak, external prefix cache hit rate
#
# EXPECTED:
#   - TTFT should be MUCH lower than Phase 1 cold
#   - Should be close to Phase 2e warm
#   - External prefix cache hit rate should be HIGH (fetched from Aerospike)
#   - Aerospike batch_read fetches 256 chunks per prefix in one round trip

# --- 3d. Run again to measure fully-warm GPU-B (L1 now populated too) ---
echo "=== PHASE 3: GPU-B FULLY WARM (L1 + Aerospike) ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 6 \
  --prefix-repetition-output-len 512 \
  --num-prompts 60 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99 — should be similar to Phase 2e (both nodes
# now fully warm with L1 + Aerospike).

docker rm -f qwen-brain 2>/dev/null


# ══════════════════════════════════════════════════════════════════════
# PHASE 4: CAPACITY BEYOND REDIS — 25 tenants × 8192-token prefixes
# ══════════════════════════════════════════════════════════════════════
#
# Purpose: Demonstrate Aerospike's capacity advantage over Redis.
# 25 tenants with 8192-token prefixes generates ~28 GB of KV cache.
# Redis would need a $2+/hr high-memory instance (r6i.2xlarge, 64 GB).
# Aerospike on HMA handles this within its storage budget.
#
# Real-world equivalent: An enterprise SaaS platform with 25 customers,
# each with unique 8K-token system prompts (custom instructions, RAG
# context, compliance rules). This volume of prefix data is where
# Aerospike's SSD-backed storage pays for itself.
#
# CAPACITY MATH:
#   25 prefixes × 8192 tokens × ~144 KB/token ≈ 28 GB KV data
#   Aerospike records: 25 × 256 chunks = 6,400 records
#   Each record: ~2-4 MB (metadata + kv_data bins)
#
#   Redis (r6i.2xlarge, 64GB):   $0.50/hr = $365/month
#   Aerospike on HMA:            depends on your instance, but SSD storage
#                                 is far cheaper per GB than RAM
# ──────────────────────────────────────────────────────────────────────

# ═══════════════════════════════════════
# ▶ FIRST: Truncate Aerospike
# ═══════════════════════════════════════
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'truncate:namespace=lmcache;set=kv_cache'

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE A — Warm Aerospike with 25 prefixes
# ═══════════════════════════════════════

# --- 4a. Restart vLLM + LMCache on GPU-A (fresh APC) ---
docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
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
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f qwen-brain
curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 4b. Warm Aerospike: 25 tenants × 8192 tokens ---
echo "=== PHASE 4: GPU-A WARMING AEROSPIKE (25 TENANTS) ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 25 \
  --prefix-repetition-output-len 512 \
  --num-prompts 125 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99

# --- 4c. Check Aerospike capacity ---
sudo docker run --rm --network host aerospike/aerospike-tools:latest \
  asinfo -h ${AEROSPIKE_HOST} -p ${AEROSPIKE_PORT} -v 'namespace/lmcache'
# Look for:
#   objects=<~6400> (25 prefixes × 256 chunks)
#   used-bytes-memory or used-bytes-disk (total KV cache stored)

# --- 4d. GPU-A warm with 25 tenants ---
echo "=== PHASE 4: GPU-A WARM (25 TENANTS) ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 25 \
  --prefix-repetition-output-len 512 \
  --num-prompts 125 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99

# ═══════════════════════════════════════
# ▶ RUN ON GPU NODE B — Fetch 25 prefixes from Aerospike
# ═══════════════════════════════════════

docker rm -f qwen-brain 2>/dev/null

docker run -d --name qwen-brain \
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
  --kv-transfer-config \
  '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'

docker logs -f qwen-brain
curl -sf http://localhost:${VLLM_PORT}/health && echo " READY" || echo " NOT READY"

# --- 4e. THE SCALE TEST: GPU-B fetches 25 prefixes from Aerospike ---
# All 25 prefixes fetched via batch_read, never locally computed.
# Each prefix = 256 chunks fetched in a single Aerospike round trip.
echo "=== PHASE 4: GPU-B COLD NODE, 25 TENANTS FROM AEROSPIKE ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 25 \
  --prefix-repetition-output-len 512 \
  --num-prompts 125 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99, external prefix cache hit rate
#
# EXPECTED:
#   - TTFT should match Phase 4d (GPU-A warm) despite GPU-B being cold
#   - 25 prefixes × 256 chunks = 6,400 batch_read operations (in 25 round trips)
#   - This volume (~28 GB) would exceed most Redis deployments

# --- 4f. GPU-B fully warm ---
echo "=== PHASE 4: GPU-B FULLY WARM (25 TENANTS) ==="
docker exec qwen-brain vllm bench serve \
  --model ${MODEL} \
  --backend openai-chat \
  --endpoint /v1/chat/completions \
  --port ${VLLM_PORT} \
  --temperature 0 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 8192 \
  --prefix-repetition-suffix-len 128 \
  --prefix-repetition-num-prefixes 25 \
  --prefix-repetition-output-len 512 \
  --num-prompts 125 \
  --request-rate 2.0

# RECORD: TTFT Mean, P99


# ══════════════════════════════════════════════════════════════════════
# PHASE 5: CLEANUP
# ══════════════════════════════════════════════════════════════════════

# On GPU-A:
docker rm -f qwen-brain 2>/dev/null

# On GPU-B:
docker rm -f qwen-brain 2>/dev/null

# On Aerospike node:
docker rm -f lmcache-aerospike 2>/dev/null

# Terminate EC2 instances when done to stop charges.


# ══════════════════════════════════════════════════════════════════════
# REAL-WORLD MAPPING
# ══════════════════════════════════════════════════════════════════════
#
# What this benchmark simulates and what to tell a customer:
#
# SCENARIO: "NovaCorp runs a SaaS platform with 25 enterprise clients.
# Each client has a custom AI assistant with a unique 8,000-token system
# prompt (company knowledge base, compliance rules, product catalog).
# Traffic is load-balanced across 2 GPU nodes."
#
# WITHOUT AEROSPIKE:
#   - Each GPU node independently computes every client's system prompt
#   - 25 clients × 8192 tokens = massive GPU waste on redundant prefill
#   - At 25 clients × 2 nodes = 50 prefix computations (25 redundant)
#   - Cold-start after deploy/crash recomputes ALL 25 prefixes
#
# WITH AEROSPIKE:
#   - First node computes each prefix once, stores KV in Aerospike
#   - Second node fetches via batch_read in ~5-10ms per prefix
#   - Total KV stored: ~28 GB (fits easily in Aerospike HMA)
#   - Node restarts recover in seconds (batch fetch from Aerospike)
#   - Total prefix computations: 25 (zero redundant)
#
# WHY AEROSPIKE OVER REDIS FOR THIS WORKLOAD:
#   28 GB KV data requirements:
#     Redis (r6i.2xlarge, 64GB RAM):  $0.50/hr = $365/month
#     Aerospike HMA (i4i.large, NVMe): $0.19/hr = $139/month
#     SAVINGS: $226/month (62% cheaper) with comparable latency
#
#   At 100 tenants (enterprise scale):
#     Redis: needs r6i.8xlarge ($2.02/hr) = $1,474/month
#     Aerospike: same i4i.large handles 400+ GB on NVMe = $139/month
#     SAVINGS: $1,335/month (91% cheaper)
#
# WHEN TO USE AEROSPIKE INSTEAD OF REDIS:
#   - Total prefix KV > 8 GB (exceeds cheap Redis instances)
#   - 10+ tenants with 4000+ token prompts
#   - RAG workloads with diverse, churning contexts
#   - Cost-sensitive deployments where SSD storage >> RAM storage
