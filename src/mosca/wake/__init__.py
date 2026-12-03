"""DROSOPHILA-WAKE: leak-free visual novelty gate, scheduler, backends, CX compass, and evaluation."""

from mosca.wake.backends import (
    LocalVLMBackend,
    VLMResponse,
    VirtualStubBackend,
    WallclockStubBackend,
)
from mosca.wake.compass import run_compass_benchmark
from mosca.wake.encoders import (
    WakeVisualEncoder,
    build_pn_projection_matrix,
    compute_frame_hash,
    encode_frame_features,
)
from mosca.wake.eval import run_stage
from mosca.wake.novelty import (
    AlwaysOnPolicy,
    CosineMemoryPolicy,
    MBNoveltyPolicy,
    PeriodicPolicy,
    build_mb_csr,
    build_random_sparse_mb_csr,
)
from mosca.wake.scheduler import WakeScheduler

__all__ = [
    "AlwaysOnPolicy",
    "CosineMemoryPolicy",
    "LocalVLMBackend",
    "MBNoveltyPolicy",
    "PeriodicPolicy",
    "VLMResponse",
    "VirtualStubBackend",
    "WakeScheduler",
    "WakeVisualEncoder",
    "WallclockStubBackend",
    "build_mb_csr",
    "build_pn_projection_matrix",
    "build_random_sparse_mb_csr",
    "compute_frame_hash",
    "encode_frame_features",
    "run_compass_benchmark",
    "run_stage",
]
