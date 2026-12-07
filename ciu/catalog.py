"""The models CIU knows how to run.

Every entry needs its architecture shape, not just its file size, because the
context headroom depends on the shape and that is the number users care about.

The shapes below are recorded from the GGUF metadata of the published files.
CIU re-reads them from the file once it is downloaded, so a wrong entry here
costs an inaccurate estimate before download, not a broken run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .budget import ModelShape

GIB = 1024 ** 3


@dataclass
class Model:
    id: str
    name: str
    repo: str                 # HuggingFace repo id
    filename: str
    size_bytes: int
    shape: ModelShape
    quant: str = "NF4DQ"
    notes: str = ""
    # Some models carry a multi-token-prediction head, which llama.cpp can use
    # for speculative decoding. Measured at 1.79x on an L4.
    has_mtp: bool = False
    n_ctx_train: int | None = None
    tags: list[str] = field(default_factory=list)

    @property
    def size_gib(self) -> float:
        return self.size_bytes / GIB

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "repo": self.repo,
            "filename": self.filename,
            "size_gib": round(self.size_gib, 2),
            "quant": self.quant,
            "notes": self.notes,
            "has_mtp": self.has_mtp,
            "tags": self.tags,
        }


CATALOG: list[Model] = [
    Model(
        id="qwen35-9b-nf4dq",
        name="Qwen3.5 9B",
        repo="KayceeSamuel/Qwen3.5-9B-NF4DQ",
        filename="Qwen3.5-9B-NF4DQ.gguf",
        size_bytes=4_666_442_720,
        # Hybrid: 8 of 32 layers use full attention, the rest are linear and
        # carry a fixed recurrent state instead of a growing cache.
        shape=ModelShape(n_layer=32, n_head_kv=4, head_dim=256, n_attn_layer=8),
        notes="Runs on 8GB machines. Verified on an Apple M1.",
        n_ctx_train=262144,
        tags=["small", "hybrid"],
    ),
    Model(
        id="ornith15-9b-nf4dq",
        name="Ornith 1.5 9B",
        repo="kayceesamuel/Ornith-1.5-9B-NF4DQ",
        filename="Ornith-1.5-9B-NF4DQ.gguf",
        size_bytes=5_098_843_744,
        # Hybrid, like the Qwen pair: 9 of 33 layers use full attention and
        # the other 24 are linear, carrying a fixed recurrent state. The 24
        # were counted from ssm_conv1d tensors in the GGUF, not derived from
        # full_attention_interval, because 33 // 4 gives 8 and is wrong.
        #
        # The vocabulary is what makes this model different from the Qwen
        # entries: 248,320 against 151,936. It drives the logits buffer,
        # which is the largest batch-scaled allocation, so leaving it at the
        # default would understate memory by about 100 MiB.
        shape=ModelShape(n_layer=33, n_head_kv=4, head_dim=256, n_embd=4096,
                         n_attn_layer=9, n_vocab=248320),
        notes="Experimental",
        n_ctx_train=262144,
        tags=["medium", "hybrid"],
    ),
    Model(
        id="qwen38-27b-nf4dq",
        name="Qwen3.8 27B",
        repo="KayceeSamuel/Qwen3.8-27B-NF4DQ",
        filename="Qwen3.8-27B-NF4DQ.gguf",
        size_bytes=14_214_251_264,
        shape=ModelShape(n_layer=64, n_head_kv=4, head_dim=256, n_attn_layer=16),
        notes="Beats Q4_K_M on quality per gigabyte and decodes 25% faster.",
        has_mtp=True,
        n_ctx_train=262144,
        tags=["large", "hybrid"],
    ),
    Model(
        id="qwen4-35b-a3b-nf4dq",
        name="Qwen4 35B A3B",
        repo="kayceesamuel/Qwen4-35B-A3B-NF4DQ",
        filename="Qwen4-35B-A3B-NF4DQ.gguf",
        size_bytes=30_608_779_328,
        # Mixture of experts: 256 experts, 8 routed plus 1 shared per token.
        # That does not change the cache arithmetic, which only depends on the
        # attention shape, but it does mean most of the weights are idle for
        # any given token, so this model tolerates expert offload far better
        # than a dense one of the same size.
        #
        # All 41 layers are counted as attention layers. The architecture has
        # an indexer that may make some of them cheaper, which was not
        # confirmed, so the estimate errs towards too much cache rather than
        # too little.
        #
        # Vocabulary 248,320, not the Qwen3.x default, and it drives the
        # logits buffer the same way Ornith's does.
        shape=ModelShape(n_layer=41, n_head_kv=2, head_dim=256, n_embd=2048,
                         n_attn_layer=41, n_vocab=248320),
        notes="Mixture of experts. Needs a 32GB card, or system memory for "
              "the experts.",
        # The multi-token-prediction head and the vision tower are published
        # as separate files, which CIU cannot pass to llama-server yet, so
        # this entry runs the model text-only without speculative decoding.
        has_mtp=False,
        n_ctx_train=1048576,
        tags=["large", "moe"],
    ),
]


def by_id(model_id: str) -> Model | None:
    return next((m for m in CATALOG if m.id == model_id), None)
