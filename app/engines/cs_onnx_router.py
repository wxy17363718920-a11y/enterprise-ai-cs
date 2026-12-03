import time
import zlib
from pathlib import Path
import numpy as np

from app.core.config import settings

VOCAB_SIZE = 4096
MAX_LEN = 48
CS_LABELS = ["POLICY_FAQ", "ORDER_BUSINESS", "HUMAN_AGENT", "CHITCHAT", "BLOCK_UNSAFE"]


def encode_cs_text(text: str) -> np.ndarray:
    cleaned = text.strip().lower()
    tokens = list(cleaned) + [cleaned[i : i + 2] for i in range(max(len(cleaned) - 1, 0))]
    ids = np.zeros((1, MAX_LEN), dtype=np.int64)
    for idx, tok in enumerate(tokens[:MAX_LEN]):
        ids[0, idx] = (zlib.crc32(tok.encode("utf-8")) % (VOCAB_SIZE - 1)) + 1
    return ids


class OnnxCSRouter:
    def __init__(self) -> None:
        self.session = None
        self._try_load()

    def _try_load(self) -> None:
        mpath = Path(settings.CS_ONNX_INT8_PATH)
        if not mpath.exists():
            return
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(mpath), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            self.session = None

    def predict(self, text: str) -> dict | None:
        if self.session is None:
            self._try_load()
        if self.session is None:
            return None
        t0 = time.perf_counter()
        input_ids = encode_cs_text(text)
        logits = self.session.run(None, {"input_ids": input_ids})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        idx = int(np.argmax(probs))
        return {
            "intent": CS_LABELS[idx],
            "confidence": float(probs[idx]),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
