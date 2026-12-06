"""BGE-M3 dense embedding wrapper with dynamic CPU/GPU memory swapping."""

import gc
from typing import List

import numpy as np


class DenseEmbedder:
    """Wrapper around HuggingFace encoder models returning L2-normalized CLS vectors."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        batch_size: int = 64,
        force_cpu: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cpu" if (force_cpu or not torch.cuda.is_available()) else "cuda"
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        print(f"Loaded embedder {model_name} on {self.device} ({dtype}).")

    def to_cpu(self) -> None:
        """Offload embedder weights from VRAM to system RAM before starting vLLM."""
        if self.device != "cpu":
            self.model.to("cpu").float()
            self.device = "cpu"
            gc.collect()
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    def to_gpu(self) -> None:
        """Move embedder weights back to CUDA for fast answer similarity scoring."""
        if self.torch.cuda.is_available() and self.device != "cuda":
            self.model.half().to("cuda")
            self.device = "cuda"

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of strings into float32 unit-normalized embeddings."""
        embs = []
        bs = self.batch_size if self.device == "cuda" else min(32, self.batch_size)
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**enc)
                cls_vec = out.last_hidden_state[:, 0]
                cls_vec = self.torch.nn.functional.normalize(cls_vec, p=2, dim=-1)
                embs.append(cls_vec.float().cpu().numpy())
        return np.vstack(embs) if embs else np.zeros((0, 1024), dtype=np.float32)
