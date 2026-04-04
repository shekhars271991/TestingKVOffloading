from lmc_aerospike_backend.adapter import AerospikeConnectorAdapter
from lmc_aerospike_backend.connector import AerospikeConnector

__all__ = ["AerospikeConnectorAdapter", "AerospikeConnector"]


def _patch_prometheus_counter():
    """Work around vLLM v1 metrics bug where LMCache prefix hits cause a
    negative prompt-token increment, crashing prometheus_client Counter.inc().
    We replace inc() with a version that silently clamps negatives to zero."""
    try:
        from prometheus_client.metrics import Counter

        _original_inc = Counter.inc

        def _safe_inc(self, amount=1, exemplar=None):
            if amount < 0:
                amount = 0
            return _original_inc(self, amount, exemplar=exemplar)

        Counter.inc = _safe_inc
    except Exception:
        pass


_patch_prometheus_counter()
