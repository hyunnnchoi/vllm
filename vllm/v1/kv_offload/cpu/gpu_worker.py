# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import json
import os
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalPageMapping,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu import io_flags as _io_flags
from vllm.v1.kv_offload.cpu import swap_blocks_triton as _sbt
from vllm.v1.worker import aris_nvtx as _nvtx
from vllm.v1.worker import ctrl_uva as _ctrl_uva
from vllm.v1.kv_offload.cpu.swap_blocks_triton import (
    THRESHOLD_BYTES,
    swap_blocks_batch,
)

logger = init_logger(__name__)


def _select_swap_blocks_fn(
    layer_refs_per_group: list[list[CanonicalKVCacheRef]],
    gpu_to_cpu: bool,
):
    """Resolve the swap_blocks function for a handler at init time."""
    # GPU->CPU is bandwidth-bound; the dedicated copy engine beats Triton.
    if gpu_to_cpu:
        return ops.swap_blocks_batch
    # Fall back to the C++ DMA path on platforms where Triton isn't usable
    # (e.g. ROCm host mappings) or where GPU kernels cannot directly
    # dereference CPU pointers (XPU lacks CUDA's unified virtual address space,
    # so the Triton kernel's tl.load(cpu_ptr) is invalid on XPU).
    if not HAS_TRITON or current_platform.is_xpu() or current_platform.is_rocm():
        return ops.swap_blocks_batch
    page_sizes = [r.page_size_bytes for g in layer_refs_per_group for r in g]
    # Triton wins only on small, 8-byte-aligned payloads.
    if (
        not page_sizes
        or max(page_sizes) >= THRESHOLD_BYTES
        or any(s % 8 for s in page_sizes)
    ):
        return ops.swap_blocks_batch
    chunk = min(triton.next_power_of_2(max(page_sizes)), 8192)
    return functools.partial(swap_blocks_batch, bytes_per_chunk=chunk)


# aris layer-wise offload (VLLM_KV_OFFLOAD_LAYERWISE=1): a CPU->GPU load is issued inside the step that schedules the
# request, one copy batch per KV-cache layer, with an event per layer; the attention layer waits on its event
# (OffloadingConnector.wait_for_layer_load), so transfer of layer l+1 overlaps the compute of layer l.
LAYERWISE = os.environ.get("VLLM_KV_OFFLOAD_LAYERWISE", "0") == "1"
# layer name of every CanonicalKVCacheRef, per KV-cache group (set by the offloading worker at registration)
REF_LAYER_NAMES: list[list[str]] = []
# layer name -> events of this step's layer-wise loads (consumed by wait_for_layer_load)
LAYER_EVENTS: dict[str, list] = {}
# aris experiment 209 run3: CPU->GPU load jobs to complete without a copy (requests sent with kv_transfer_params
# {"aris_free_load": true}, i.e. calls the run treats as GPU hits); filled by the offloading worker before submit_load
FREE_LOAD_JOBS: set[int] = set()

# aris Baton-style layer-wise offload (VLLM_KV_OFFLOAD_LAYERWISE=2), after the layer-wise
# H2D of /home/work/yhgo/baton-incremental-v023 (load path only; no LAS scheduler, no
# prediction or speculative prefetch). A CPU-tier load stays asynchronous (submitted after
# the forward is launched), but the background thread submits it one layer at a time in
# layer order with at most LW_WINDOW layers in flight, publishing an event per layer. When
# layer 0 has arrived the request is reported to the scheduler (io_flags early completion)
# and runs in the next step; that step's forward waits per layer only for the loads of the
# requests it computes (wait_layer), so the rest of the transfer overlaps the forward.
LAYERWISE_ASYNC = os.environ.get("VLLM_KV_OFFLOAD_LAYERWISE", "0") == "2"
LW_WINDOW = int(os.environ.get("VLLM_KV_OFFLOAD_LW_WINDOW", "2"))
LW_JOBS: dict[int, "Transfer"] = {}
LW_COND = threading.Condition()


def wait_layer(job_id: int, layer_name: str, stream) -> None:
    """Make `stream` wait for `layer_name` of layer-wise load `job_id` (host waits only
    until the background thread has submitted that layer)."""
    t = LW_JOBS.get(job_id)
    if t is None or t.layer_events is None:
        return
    deadline = time.monotonic() + 60.0
    with LW_COND:
        while layer_name not in t.layer_events and not t.submitted:
            if not LW_COND.wait(timeout=0.05) and time.monotonic() > deadline:
                raise RuntimeError(f"layer-wise load {job_id}: {layer_name} never published")
        ev = t.layer_events.get(layer_name)
    stream.wait_event(ev if ev is not None else t.end_event)


def _verify_load(transfer, n: int) -> tuple[int, int]:
    """Compare n random descriptors of a finished CPU->GPU load: GPU destination
    bytes (copied back with cuMemcpyDtoH) against the pinned CPU source."""
    import ctypes
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    k = transfer.num_ops
    rng = np.random.default_rng(transfer.job_id)
    # merged copies (VLLM_KV_COALESCE) can be hundreds of MiB: sample with replacement and
    # compare one 64 KiB window at a random 8-byte-aligned offset inside each sampled copy
    idx = rng.choice(k, size=n if _COALESCE else min(n, k), replace=_COALESCE and k < n)
    src = transfer.batch_src[:k].numpy()
    dst = transfer.batch_dst[:k].numpy()
    sizes = transfer.batch_sizes[:k].numpy()
    bad = 0
    for i in idx:
        size = int(sizes[i])
        win = min(size, 65536)
        off = int(rng.integers(0, (size - win) // 8 + 1)) * 8 if _COALESCE else 0
        size = win if _COALESCE else size
        buf = ctypes.create_string_buffer(size)
        rc = lib.cuMemcpyDtoH_v2(buf, int(dst[i]) + off, size)
        if rc != 0 or buf.raw != ctypes.string_at(int(src[i]) + off, size):
            bad += 1
    return len(idx), bad


@dataclass
class Transfer:
    job_id: int
    stream: torch.cuda.Stream
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    batch_src: torch.Tensor
    batch_dst: torch.Tensor
    batch_sizes: torch.Tensor
    # Paced CPU->GPU submission (aris/layout-pacing): descriptors not yet
    # submitted are src/dst/sizes[next_op:num_ops]; end_event is recorded only
    # after the last chunk, so `submitted` guards queries on it.
    num_ops: int = 0
    next_op: int = 0
    submitted: bool = True
    is_src_access_order_any: bool = False
    t_submit: float = 0.0
    t_ret: float = 0.0
    # VLLM_ARIS_TRACE: engine batch id (sid) of the worker call that submitted the copy
    bid: int = -1
    # wall-clock times when the monitor thread first saw start/end complete
    t_start_seen: float = 0.0
    t_end_seen: float = 0.0
    # Baton-style layer-wise load: [layer name, first op, end op] per layer, the
    # published per-layer events, the next layer to submit, layer 0 seen complete
    layer_groups: list | None = None
    layer_events: dict | None = None
    layer_next: int = 0
    first_ready: bool = False
    # path actually used for the copy ("" = the control mode); "sm" for a load routed by the "B" queue flag
    path: str = ""
    # "evq": chunks submitted from the pre-forward hook (after an input-ready event) / without it
    evq_hook: int = 0
    evq_fallback: int = 0
    # copies before VLLM_KV_COALESCE merged them (130); num_ops is the count submitted
    ops_raw: int = 0
    # queue flag "p" (130): the load goes as pitched 2D copies, one per block, in chunks of whole blocks.
    # pitched = (layers, page, src pitch, dst pitch); pb_next / pb_n = blocks submitted / total; next_op
    # follows as pb_next x layers (descriptor equivalents) for the queue cap and SRPT.
    pitched: tuple | None = None
    pb_next: int = 0
    pb_n: int = 0
    # host time of the queue-mode chunk submissions (largest single call, total)
    pump_max_ms: float = 0.0
    pump_sum_ms: float = 0.0
    # staged load (132): host descriptor arrays and the GPU destination table, held until the transfer finishes
    keep: list | None = None
    # E2 staged SRPT job (_StageJob): submitted half by half by _pump_stage; `submitted` turns True after the last half
    stage_job: object | None = None


def compute_sub_block_ptrs(
    block_ids: np.ndarray,
    blocks_per_chunk: int,
    output: np.ndarray,
    tensor: torch.Tensor,
    skip_count: int = 0,
):
    """
    Compute byte pointers for sub-blocks of the given block IDs.

    Each block in block_ids contains blocks_per_chunk sub-blocks.
    The pointer for sub-block j of block b is:
        base_ptr + b * row_stride + j * block_page_size

    where block_page_size = tensor.shape[1] // blocks_per_chunk (gpu page size).

    This handles tensors where row_stride != blocks_per_chunk * block_page_size
    (e.g. non-contiguous CPU tensors).

    Args:
        block_ids: array of block IDs at the tensor's native granularity.
        blocks_per_chunk: number of sub-blocks per block.
        output: pre-allocated pointer array to write pointers into.
        tensor: the source or destination tensor.
        skip_count: sub-blocks to skip in the first block.
    """
    assert skip_count < blocks_per_chunk

    num_sub_blocks = len(output)
    base_ptr = tensor.data_ptr()
    row_stride = tensor.stride(0)

    if blocks_per_chunk == 1:
        # Fast path: 1:1 mapping, no sub-block expansion needed.
        output[:] = base_ptr + block_ids.astype(np.uint64)[:num_sub_blocks] * row_stride
        return

    # Vectorized expansion for blocks_per_chunk > 1.
    assert tensor.shape[1] % blocks_per_chunk == 0
    block_page_size = tensor.shape[1] // blocks_per_chunk
    sub_offsets = np.arange(blocks_per_chunk, dtype=np.uint64) * block_page_size
    # (num_blocks, 1) + (1, blocks_per_chunk) -> (num_blocks, blocks_per_chunk)
    all_ptrs = (
        base_ptr + block_ids.astype(np.uint64)[:, np.newaxis] * row_stride
    ) + sub_offsets[np.newaxis, :]
    # Flatten and apply skip_count / truncation
    flat = all_ptrs.ravel()
    output[:] = flat[skip_count : skip_count + num_sub_blocks]


class CopyPlan(NamedTuple):
    """Precomputed fragment-copy template for one data ref under the canonical
    CPU layout, unrolled from the ref's mapped runs. Offsets are relative to
    the per-block base pointers on each side."""

    frag_offsets_src: np.ndarray
    frag_offsets_dst: np.ndarray
    frag_sizes: np.ndarray
    total_bytes: int

    @property
    def num_frags(self) -> int:
        return len(self.frag_sizes)


def _build_copy_plan(ref: CanonicalKVCacheRef, gpu_to_cpu: bool) -> CopyPlan:
    """Unroll one data ref's mapped runs into a per-fragment CopyPlan."""
    mapping = ref.mapping
    assert mapping is not None
    local: list[int] = []
    canonical: list[int] = []
    sizes: list[int] = []
    for run in mapping.runs:
        for i in range(run.num_fragments):
            local.append(run.local_offset + i * run.local_stride)
            canonical.append(run.canonical_offset + i * run.canonical_stride)
            sizes.append(run.fragment_size)
    src, dst = (local, canonical) if gpu_to_cpu else (canonical, local)
    return CopyPlan(
        frag_offsets_src=np.asarray(src, dtype=np.uint64),
        frag_offsets_dst=np.asarray(dst, dtype=np.uint64),
        frag_sizes=np.asarray(sizes, dtype=np.int64),
        total_bytes=sum(sizes),
    )


def _canonical_page_ids(
    block_ids: np.ndarray, blocks_per_chunk: int, count: int, skip_count: int
) -> np.ndarray:
    """Global canonical page ids matching compute_sub_block_ptrs' enumeration.
    These identify canonical pages consistently across ranks, so they key
    CanonicalPageMapping.is_writer rotation."""
    if blocks_per_chunk == 1:
        return block_ids[:count]
    flat = (
        block_ids[:, np.newaxis] * blocks_per_chunk + np.arange(blocks_per_chunk)
    ).ravel()
    return flat[skip_count : skip_count + count]


def _canonical_block_sizes(
    layer_refs_per_group: list[list[CanonicalKVCacheRef]], num_tensors: int
) -> list[int]:
    """Canonical CPU bytes per GPU block for each tensor, taken from the refs'
    mappings. Requires every ref to carry a mapping."""
    canonical_bytes_per_block = [0] * num_tensors
    for layer_refs in layer_refs_per_group:
        for ref in layer_refs:
            assert ref.mapping is not None
            canonical_bytes_per_block[ref.tensor_idx] = max(
                canonical_bytes_per_block[ref.tensor_idx],
                ref.mapping.canonical_page_size_bytes,
            )
    assert all(size > 0 for size in canonical_bytes_per_block)
    return canonical_bytes_per_block


def pin_mmap_region(region: SharedOffloadRegion) -> None:
    """Register the entire mmap as CUDA pinned memory via cudaHostRegister."""
    if not current_platform.is_cuda_alike():
        logger.info(
            "Skipping mmap host registration on %s; cudaHostRegister is only "
            "available on CUDA/ROCm.",
            current_platform.device_name,
        )
        return

    rank = region.rank

    base_ptr = region._base.data_ptr()
    result = torch.cuda.cudart().cudaHostRegister(base_ptr, region.total_size_bytes, 0)
    if result.value != 0:
        logger.warning(
            "cudaHostRegister failed for rank=%d (code=%d) — "
            "transfers will still work but may be slower (unpinned DMA)",
            rank,
            result,
        )
    else:
        logger.debug(
            "cudaHostRegister rank=%d %.2f GB",
            rank,
            region.total_size_bytes / 1e9,
        )
        region.is_pinned = True


# CPU-tier shared region of this worker (for the "ipc" baseline: the loader process maps the same file)
_IPC_REGION = None


def _new_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pin = PIN_MEMORY
    # CUDA cache_kernels.cu requires int64; XPU DMA engine requires uint64.
    ptr_dtype = torch.uint64 if current_platform.is_xpu() else torch.int64
    return (
        torch.empty(num_copy_ops, dtype=ptr_dtype, pin_memory=pin),
        torch.empty(num_copy_ops, dtype=ptr_dtype, pin_memory=pin),
        torch.empty(num_copy_ops, dtype=ptr_dtype, pin_memory=pin),
    )


def _split_descriptors(
    src: np.ndarray, dst: np.ndarray, sizes: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """aris/layout-ctrlpath (121): cut every copy into k contiguous pieces of
    equal size, same bytes and order (pace control suffix "@x<k>")."""
    piece = sizes // k
    if np.any(piece * k != sizes) or np.any(piece % 8):
        raise ValueError(f"split {k} needs copy sizes divisible by {8 * k}")
    offs = np.arange(k, dtype=np.int64) * piece[:, None]
    return (src[:, None] + offs).ravel(), (dst[:, None] + offs).ravel(), np.repeat(piece, k)


# aris experiment 130 (VLLM_KV_COALESCE=1): merge copies that continue each other on both sides
_COALESCE = os.environ.get("VLLM_KV_COALESCE", "0") == "1"


def _coalesce_descriptors(src: np.ndarray, dst: np.ndarray, sizes: np.ndarray, n: int) -> int:
    """aris/layout-ctrlpath (130): merge each run of copies whose source and destination ranges
    both continue the previous copy into one copy, in place; returns the new copy count.
    Order and bytes are unchanged; only adjacent pairs merge, so any layout is safe."""
    s, d, z = src[:n], dst[:n], sizes[:n]
    cont = (s[1:] == s[:-1] + z[:-1]) & (d[1:] == d[:-1] + z[:-1])
    if not cont.any():
        return n
    starts = np.flatnonzero(np.concatenate(([True], ~cont)))
    merged, s0, d0 = np.add.reduceat(z, starts), s[starts], d[starts]
    m = len(starts)
    src[:m], dst[:m], sizes[:m] = s0, d0, merged
    return m


# aris experiment 130 (VLLM_KV_PITCHED=1): a CPU->GPU load whose copies are all layers of each block, with constant
# per-layer pitches on both sides, goes as one pitched 2D copy per block (width = page, height = layers). Block ids
# need not be contiguous (9-25 Idea 1; A100 pilot P5: 98% of a flat copy with 1/L of the descriptors).
_PITCHED = os.environ.get("VLLM_KV_PITCHED", "0") in ("1", "3")
# aris experiment 224 (VLLM_KV_PITCHED=3): the same per-block 2D copies, submitted as one cuMemcpy3DBatchAsync call
# per load (depth 1), so that a load reaches the driver in one batch call as in stock vLLM, with 1/L of the copies.
_PITCHED_BATCH = os.environ.get("VLLM_KV_PITCHED", "0") == "3"
_CUDRV = None
# CUDA_MEMCPY3D_BATCH_OP (cuda.h 13): two 40-byte operands {type, ptr, rowLength, layerHeight, locHint{type, id}},
# extent {width, height, depth}, srcAccessOrder, flags = 112 bytes (layout checked in exp 130, cs130_contend2.py)
_OP3D = np.dtype({"names": ["st", "sp", "srow", "slay", "sloc", "sid", "dt", "dp", "drow", "dlay", "dloc", "did",
                            "w", "h", "d", "order", "flags"],
                  "formats": ["<i4", "<u8", "<u8", "<u8", "<i4", "<i4", "<i4", "<u8", "<u8", "<u8", "<i4", "<i4",
                              "<u8", "<u8", "<u8", "<i4", "<u4"],
                  "offsets": [0, 8, 16, 24, 32, 36, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108], "itemsize": 112})
_CUDART = None


def _pitched_plan(src: np.ndarray, dst: np.ndarray, sizes: np.ndarray, n_blocks: int):
    """(layers, page, src pitch, dst pitch) when the copies are ref-major, n_blocks per layer, one equal page each,
    and every layer sits at a constant offset from the previous one on both sides; else None."""
    k = len(sizes)
    if n_blocks < 1 or k % n_blocks or k // n_blocks < 2:
        return None
    n_layers, page = k // n_blocks, int(sizes[0])
    if not (sizes == page).all():
        return None
    s, d = src.reshape(n_layers, n_blocks), dst.reshape(n_layers, n_blocks)
    sp, dp = int(s[1, 0] - s[0, 0]), int(d[1, 0] - d[0, 0])
    if sp < page or dp < page:
        return None
    lay = np.arange(n_layers, dtype=np.int64)[:, None]
    if not ((s - s[0]) == lay * sp).all() or not ((d - d[0]) == lay * dp).all():
        return None
    return n_layers, page, sp, dp


def _cudart():
    global _CUDART
    if _CUDART is None:
        import ctypes
        names = ["libcudart.so.13", "libcudart.so.12",
                 os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib", "libcudart.so.13"),
                 os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cuda_runtime", "lib", "libcudart.so.12")]
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("VLLM_KV_PITCHED: libcudart not found")
        c_sz, c_vp = ctypes.c_size_t, ctypes.c_void_p
        lib.cudaMemcpy2DAsync.argtypes = [c_vp, c_sz, c_vp, c_sz, c_sz, c_sz, ctypes.c_int, c_vp]
        _CUDART = lib
    return _CUDART


def _pitched_copies(src: torch.Tensor, dst: torch.Tensor, plan, n_blocks: int, stream, lo: int = 0,
                    hi: int | None = None) -> None:
    """Blocks lo..hi-1 (default all) of a load whose plan _pitched_plan returned; src/dst hold the layer-major
    descriptors, so their first n_blocks entries are the layer-0 addresses of the blocks."""
    n_layers, page, sp, dp = plan
    f = _cudart().cudaMemcpy2DAsync
    s0, d0, h = src[:n_blocks].numpy(), dst[:n_blocks].numpy(), stream.cuda_stream
    for i in range(lo, n_blocks if hi is None else hi):
        rc = f(int(d0[i]), dp, int(s0[i]), sp, page, n_layers, 4, h)   # 4 = cudaMemcpyDefault
        if rc:
            raise RuntimeError(f"cudaMemcpy2DAsync failed ({rc}) at block {i}")


def _pitched_ops3d(s0: np.ndarray, d0: np.ndarray, plan) -> np.ndarray:
    """One CUDA_MEMCPY3D_BATCH_OP per block: width = page, height = layers, depth 1, pitches of the plan."""
    n_layers, page, sp, dp = plan
    a = np.zeros(len(s0), dtype=_OP3D)
    a["st"] = a["dt"] = 1                  # CU_MEMCPY_OPERAND_TYPE_POINTER
    a["sp"], a["dp"] = s0, d0
    a["srow"], a["drow"] = sp, dp
    a["slay"] = a["dlay"] = n_layers
    a["sloc"], a["dloc"] = 2, 1            # locHint host / device (ignored for pinned and device memory)
    a["w"], a["h"], a["d"] = page, n_layers, 1
    a["order"] = 3                         # CU_MEMCPY_SRC_ACCESS_ORDER_ANY, as stock loads
    return a


def _pitched_batch3d(src: torch.Tensor, dst: torch.Tensor, plan, n_blocks: int, stream) -> None:
    """All blocks of a load (as _pitched_copies) in one cuMemcpy3DBatchAsync call."""
    global _CUDRV
    if _CUDRV is None:
        import ctypes
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemcpy3DBatchAsync_v2.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p]
        lib.cuMemcpy3DBatchAsync_v2.restype = ctypes.c_int
        _CUDRV = lib
    ops_ = _pitched_ops3d(src[:n_blocks].numpy().astype(np.uint64), dst[:n_blocks].numpy().astype(np.uint64), plan)
    rc = _CUDRV.cuMemcpy3DBatchAsync_v2(len(ops_), ops_.ctypes.data, 0, stream.cuda_stream)
    if rc:
        raise RuntimeError(f"cuMemcpy3DBatchAsync failed ({rc}) for {n_blocks} blocks")


# aris experiment 132 (control "ctrlstage:<B>:<P>[:<W>:<J>]", or "stage:..." without the SM control path): a CPU->GPU
# load whose 48 per-layer pages of each block sit in one contiguous CPU row (chunk-major tier, _pitched_plan with
# src pitch == page) is copied by DMA one row per block (rows of consecutive chunks merged) into a GPU staging buffer
# of two halves of B rows; a Triton kernel with P programs then scatters each half's pages to their places in the
# default GPU layout, inside HBM. DMA (transfer stream) and scatter (one stream per handler) are chained with events at
# submit time, the halves alternating, so nothing is refilled later. On H100 the copy engine slows under decode load
# for every far jump inside a copy (exp 130); the staging DMA has none.
if HAS_TRITON:

    @triton.jit(do_not_specialize=["n_jobs", "n_blocks", "b0"])
    def _stage_scatter_kernel(stage, dst_tab, n_jobs, n_layers, n_blocks, b0, page_words,
                              J: tl.constexpr, WORDS: tl.constexpr):
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        rows = tl.arange(0, J)
        cols = tl.arange(0, WORDS)
        base = pid * J
        while base < n_jobs:
            jobs = base + rows
            jm = jobs < n_jobs
            blk = jobs // n_layers
            lay = jobs - blk * n_layers
            src = stage + jobs.to(tl.int64) * page_words
            dst = tl.load(dst_tab + (lay * n_blocks + b0 + blk), mask=jm, other=0).to(tl.pointer_type(tl.int64))
            for start in range(0, page_words, WORDS):
                idx = start + cols
                m = jm[:, None] & (idx[None, :] < page_words)
                d = tl.load(src[:, None] + idx[None, :], mask=m, other=0)
                tl.store(dst[:, None] + idx[None, :], d, mask=m)
            base += nprog * J


def _stage_warmup(device, P: int, W: int, J: int) -> None:
    """Compile the scatter kernel once (n_jobs = 0 launches no work)."""
    if not HAS_TRITON:
        return
    buf = torch.zeros(8, dtype=torch.int64, device=device)
    _stage_scatter_kernel[(P,)](buf, buf, 0, 48, 8840, 0, 8192, J=J, WORDS=1024, num_warps=W)


# aris experiment 243 (flag "g" on "ctrlstage:<B>:<P>[:<W>:<J>]", e.g. "ctrlstage:128:132:g"): a GPU->CPU store as the
# mirror of the staged load. A Triton kernel with P programs gathers the L per-layer pages of each block from the default
# GPU layout into one contiguous row of a GPU staging buffer (two halves of B rows), then the DMA engine copies one row
# per block (rows of consecutive CPU blocks merged) to the CPU row of that block. So a store submits about 1/L of the
# page copies of a stock store. Gather (one stream per handler) and DMA (transfer stream) are chained with events at
# submit time, the halves alternating. Only stores whose CPU rows hold the L pages of a block contiguously are staged.
if HAS_TRITON:

    @triton.jit(do_not_specialize=["n_jobs", "n_blocks", "b0"])
    def _stage_gather_kernel(stage, src_tab, n_jobs, n_layers, n_blocks, b0, page_words,
                             J: tl.constexpr, WORDS: tl.constexpr):
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        rows = tl.arange(0, J)
        cols = tl.arange(0, WORDS)
        base = pid * J
        while base < n_jobs:
            jobs = base + rows
            jm = jobs < n_jobs
            blk = jobs // n_layers
            lay = jobs - blk * n_layers
            dst = stage + jobs.to(tl.int64) * page_words
            src = tl.load(src_tab + (lay * n_blocks + b0 + blk), mask=jm, other=0).to(tl.pointer_type(tl.int64))
            for start in range(0, page_words, WORDS):
                idx = start + cols
                m = jm[:, None] & (idx[None, :] < page_words)
                d = tl.load(src[:, None] + idx[None, :], mask=m, other=0)
                tl.store(dst[:, None] + idx[None, :], d, mask=m)
            base += nprog * J


def _gather_warmup(device, P: int, W: int, J: int) -> None:
    """Compile the gather kernel once (n_jobs = 0 launches no work)."""
    if not HAS_TRITON:
        return
    buf = torch.zeros(8, dtype=torch.int64, device=device)
    _stage_gather_kernel[(P,)](buf, buf, 0, 48, 8840, 0, 8192, J=J, WORDS=1024, num_warps=W)


def _staged_store(src_t: torch.Tensor, dst_np: np.ndarray, op_idx: int, n_blocks: int, plan, stream, gather_stream,
                  end_event, stage_buf: torch.Tensor, stage_blocks: int, P: int, W: int, J: int, keep: list):
    """Enqueue a staged store (see above) on the current stream (= stream, the transfer stream, which has already
    waited for the compute stream). src_t / dst_np hold the store's layer-major copy list (GPU page addresses / CPU
    addresses; the first n_blocks entries of dst_np are the CPU row bases). end_event is recorded on stream after the
    last DMA. Returns (halves, DMA copies). Device tensors and host arrays are appended to keep."""
    n_layers, page, _, _ = plan
    row = n_layers * page
    half = stage_blocks * row
    base = stage_buf.data_ptr()
    stage64 = stage_buf.view(torch.int64)
    src_tab = torch.empty(op_idx, dtype=torch.int64, device=stage_buf.device)
    _tab_src = src_t[:op_idx].view(torch.int64)
    if not _ctrl_uva.table_upload(src_tab, _tab_src):
        src_tab.copy_(_tab_src, non_blocking=True)   # on the transfer stream (SM copy when ctrl_uva is on)
    src_tab.record_stream(gather_stream)
    keep.append(src_tab)
    ready = torch.Event()
    ready.record(stream)                  # model computation done (transfer stream's barrier) and the table landed
    gather_stream.wait_event(ready)
    rows = np.ascontiguousarray(dst_np[:n_blocks]).astype(np.int64)
    n_chunks = (n_blocks + stage_blocks - 1) // stage_blocks
    drained, copies = [], 0
    for j in range(n_chunks):
        b0, b1 = j * stage_blocks, min(n_blocks, (j + 1) * stage_blocks)
        h = j % 2
        if j >= 2:
            gather_stream.wait_event(drained[j - 2])   # the DMA out of this half is done
        nb = b1 - b0
        with torch.cuda.stream(gather_stream):
            _stage_gather_kernel[(P,)](stage64[h * half // 8:], src_tab, nb * n_layers, n_layers, n_blocks, b0,
                                       page // 8, J=J, WORDS=1024, num_warps=W)
        gathered = torch.Event()
        gathered.record(gather_stream)
        stream.wait_event(gathered)
        s = base + h * half + np.arange(nb, dtype=np.int64) * row
        d = rows[b0:b1].copy()
        z = np.full(nb, row, dtype=np.int64)
        m = _coalesce_descriptors(s, d, z, nb)
        copies += m
        st, dt_, zt = torch.from_numpy(s[:m]), torch.from_numpy(d[:m]), torch.from_numpy(z[:m])
        keep.extend((st, dt_, zt))
        ops.swap_blocks_batch(st, dt_, zt, is_src_access_order_any=False)
        done = torch.Event()
        done.record(stream)
        drained.append(done)
    end_event.record(stream)
    return n_chunks, copies


def _verify_store(transfer, n: int) -> tuple[int, int]:
    """Compare n random page copies of a finished GPU->CPU store: GPU source bytes (cuMemcpyDtoH) against the CPU
    destination. Debug only: a source block that the engine reused before this check reports a false mismatch."""
    import ctypes
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    k = transfer.ops_raw or transfer.num_ops
    rng = np.random.default_rng(transfer.job_id)
    idx = rng.choice(k, size=min(n, k), replace=False)
    src = transfer.batch_src[:k].numpy()
    dst = transfer.batch_dst[:k].numpy()
    sizes = transfer.batch_sizes[:k].numpy()
    bad = 0
    for i in idx:
        size = int(sizes[i])
        buf = ctypes.create_string_buffer(size)
        rc = lib.cuMemcpyDtoH_v2(buf, int(src[i]), size)
        if rc != 0 or buf.raw != ctypes.string_at(int(dst[i]), size):
            bad += 1
    return len(idx), bad


def _staged_load(src_np: np.ndarray, dst_t: torch.Tensor, op_idx: int, n_blocks: int, plan, stream, scatter_stream,
                 end_event, stage_buf: torch.Tensor, stage_blocks: int, P: int, W: int, J: int, keep: list):
    """Enqueue a staged load (see above). src_np/dst_t hold the load's layer-major copy list (row bases are the
    layer-0 entries of src); end_event is recorded on scatter_stream after the last scatter. Returns (halves filled,
    DMA copies). Host arrays handed to the DMA call are appended to keep (held until the transfer finishes)."""
    n_layers, page, _, _ = plan
    row = n_layers * page
    half = stage_blocks * row
    base = stage_buf.data_ptr()
    stage64 = stage_buf.view(torch.int64)
    dst_tab = torch.empty(op_idx, dtype=torch.int64, device=stage_buf.device)
    _tab_src = dst_t[:op_idx].view(torch.int64)
    if not _ctrl_uva.table_upload(dst_tab, _tab_src):   # aris 236: path scope; otherwise as before
        dst_tab.copy_(_tab_src, non_blocking=True)   # on the transfer stream, first
    dst_tab.record_stream(scatter_stream)
    keep.append(dst_tab)
    rows = np.ascontiguousarray(src_np[:n_blocks]).astype(np.int64)
    n_chunks = (n_blocks + stage_blocks - 1) // stage_blocks
    scattered, copies = [], 0
    for j in range(n_chunks):
        b0, b1 = j * stage_blocks, min(n_blocks, (j + 1) * stage_blocks)
        h = j % 2
        if j >= 2:
            stream.wait_event(scattered[j - 2])   # this half is free again
        nb = b1 - b0
        s = rows[b0:b1].copy()
        d = base + h * half + np.arange(nb, dtype=np.int64) * row
        z = np.full(nb, row, dtype=np.int64)
        m = _coalesce_descriptors(s, d, z, nb)
        copies += m
        st, dt_, zt = torch.from_numpy(s[:m]), torch.from_numpy(d[:m]), torch.from_numpy(z[:m])
        keep.extend((st, dt_, zt))
        ops.swap_blocks_batch(st, dt_, zt, is_src_access_order_any=True)
        landed = torch.Event()
        landed.record(stream)
        scatter_stream.wait_event(landed)
        with torch.cuda.stream(scatter_stream):
            _stage_scatter_kernel[(P,)](stage64[h * half // 8:], dst_tab, nb * n_layers, n_layers, n_blocks, b0,
                                        page // 8, J=J, WORDS=1024, num_warps=W)
        done = torch.Event()
        done.record(scatter_stream)
        scattered.append(done)
    end_event.record(scatter_stream)
    return n_chunks, copies


# aris E2 (control "ctrlstage:<B>:<P>[:<W>:<J>]:s"): the staged load above with shortest-remaining-first order between
# restores, one staging half at a time. Every job's DMA runs on one DMA stream (submit order = DMA order) into slot
# g % 2 (g = global half count) after that slot's last scatter, and its scatter runs on the scatter stream after the DMA
# lands. At most two halves are submitted but not yet scattered, so a newly queued short restore waits for at most two
# halves. A job's end event is recorded after its last scatter and only then is the job marked submitted: pooled end
# events were recorded by earlier transfers, so an end event alone never says that a queued job finished.
@dataclass(eq=False)
class _StageJob:
    rows: np.ndarray              # CPU row base of each block (the layer-0 entries of the layer-major copy list)
    dst_tab: torch.Tensor         # GPU destination of every page, layer-major, on the GPU
    n_blocks: int
    plan: tuple                   # (layers, page, src pitch, dst pitch) from _pitched_plan
    B: int                        # rows per staging half
    P: int
    W: int
    J: int
    ready: torch.Event            # after the destination table upload (and the transfer stream's compute barrier)
    end_event: torch.Event
    keep: list                    # host descriptor arrays and dst_tab, held until the transfer finishes
    n_halves: int = 0
    next: int = 0                 # halves submitted
    copies: int = 0               # DMA copies after merging consecutive rows
    seq: int = 0                  # arrival order (ties)
    submitted: bool = False
    host_max_ms: float = 0.0      # host time of the half submissions (largest, total)
    host_sum_ms: float = 0.0
    transfer: object = None
    t_create: float = 0.0         # VLLM_KV_SQ_DEBUG: host times (create, ready first seen, first half) and the stream
    t_ready_seen: float = 0.0     # the transfer stream waited on (cuda_stream handle, 0 = legacy default stream)
    t_first: float = 0.0
    cur_stream: int = -1


class _StageQueue:
    """Jobs of the E2 staged restore. Callers hold the handler lock."""

    def __init__(self):
        self.jobs: list[_StageJob] = []
        self.inflight: deque = deque()            # done events of halves submitted but not yet scattered
        self.slot_free: list = [None, None]       # last scatter (or fence) per staging slot
        self.halves = 0
        self.seq = 0
        self.B = 0
        self.dma_stream = None

    def pending(self) -> bool:
        return bool(self.jobs)

    def fence(self, event) -> None:
        """Both slots stay busy until `event` (a FIFO staged load's end event, or the end of the scatter stream)."""
        self.slot_free = [event, event]

    def add(self, job: _StageJob, stage_buf: torch.Tensor, scatter_stream) -> None:
        job.n_halves = (job.n_blocks + job.B - 1) // job.B
        if job.B != self.B and (self.jobs or self.inflight):
            # a different half size moves the slot boundaries: submit what is queued and start after all of it
            self.pump(stage_buf, scatter_stream, force=True)
            tail = torch.Event()
            tail.record(scatter_stream)
            self.fence(tail)
        self.B = job.B
        if self.dma_stream is None:
            self.dma_stream = torch.cuda.Stream(device=stage_buf.device)
        job.seq = self.seq
        self.seq += 1
        self.jobs.append(job)

    def pump(self, stage_buf: torch.Tensor, scatter_stream, force: bool = False) -> list[_StageJob]:
        """Submit halves, shortest remaining job first (ties: earliest), at most two in flight (all with force).
        Returns the jobs whose last half was submitted (end event recorded) by this call."""
        while self.inflight and self.inflight[0].query():
            self.inflight.popleft()
        finished = []
        while self.jobs and (force or len(self.inflight) < 2):
            # a job joins once its destination table and compute barrier are done (ready), so that a new job's wait
            # never holds up the DMA stream that the running job's halves share (with force every job joins: the
            # DMA stream then waits on the GPU)
            cands = []
            for j in self.jobs:
                if force or j.next > 0:
                    cands.append(j)
                elif j.ready.query():
                    if j.t_ready_seen == 0.0:
                        j.t_ready_seen = time.time()
                    cands.append(j)
            if not cands:
                break
            job = min(cands, key=lambda j: (j.n_halves - j.next, j.seq))
            self._submit_half(job, stage_buf, scatter_stream)
            if job.next == job.n_halves:
                job.end_event.record(scatter_stream)
                job.submitted = True
                self.jobs.remove(job)
                finished.append(job)
        return finished

    def _submit_half(self, job: _StageJob, stage_buf: torch.Tensor, scatter_stream) -> None:
        t0 = time.perf_counter()
        n_layers, page, _, _ = job.plan
        row = n_layers * page
        half = job.B * row
        j = job.next
        b0, b1 = j * job.B, min(job.n_blocks, (j + 1) * job.B)
        nb = b1 - b0
        h = self.halves % 2
        s = job.rows[b0:b1].copy()
        d = stage_buf.data_ptr() + h * half + np.arange(nb, dtype=np.int64) * row
        z = np.full(nb, row, dtype=np.int64)
        m = _coalesce_descriptors(s, d, z, nb)
        st, dt_, zt = torch.from_numpy(s[:m]), torch.from_numpy(d[:m]), torch.from_numpy(z[:m])
        job.keep.extend((st, dt_, zt))
        ds = self.dma_stream
        if j == 0:
            job.t_first = time.time()
            ds.wait_event(job.ready)
        if self.slot_free[h] is not None:
            ds.wait_event(self.slot_free[h])   # this slot's last scatter (or a fence)
        with torch.cuda.stream(ds):
            ops.swap_blocks_batch(st, dt_, zt, is_src_access_order_any=True)
            landed = torch.Event()
            landed.record(ds)
        scatter_stream.wait_event(landed)
        stage64 = stage_buf.view(torch.int64)
        with torch.cuda.stream(scatter_stream):
            _stage_scatter_kernel[(job.P,)](stage64[h * half // 8:], job.dst_tab, nb * n_layers, n_layers, job.n_blocks,
                                            b0, page // 8, J=job.J, WORDS=1024, num_warps=job.W)
        done = torch.Event()
        done.record(scatter_stream)
        self.slot_free[h] = done
        self.inflight.append(done)
        self.halves += 1
        job.next += 1
        job.copies += m
        dt = (time.perf_counter() - t0) * 1e3
        job.host_max_ms = max(job.host_max_ms, dt)
        job.host_sum_ms += dt


# aris experiment 133 (control "strata:<blocks>[:<warps>]"): bulk restore through Strata's GPU-assisted I/O kernel
# (SGLang HiCache, strata_transfer.cu next to this file, built by nvcc into the library named by VLLM_STRATA_LIB).
# 135: the library also exports strata_restore_pf_pf, the same kernel for a block-outer GPU KV cache (BLHNC).
_STRATA_FN: dict = {}


def _strata_fn(name: str = "strata_restore_pf_lf"):
    if name not in _STRATA_FN:
        import ctypes
        lib = ctypes.CDLL(os.environ["VLLM_STRATA_LIB"])
        f = getattr(lib, name)
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 7 + [ctypes.c_void_p]
        _STRATA_FN[name] = f
    return _STRATA_FN[name]


# aris experiment 135: (layers, page bytes per layer) of a packed block-outer KV cache (e.g. VLLM_KV_CACHE_LAYOUT=BLHNC),
# which the offloading worker moves as one region of layers x page bytes per block; set by offloading/worker.py.
PACKED_LAYERS: tuple[int, int] | None = None


def _strata_load_packed(src_np: np.ndarray, dst_np: np.ndarray, sizes_np: np.ndarray, stream, block_quota: int,
                        warps: int, keep: list) -> bool:
    """135: Strata restore for a packed block-outer KV cache. Every copy is one whole block of PACKED_LAYERS = (layers,
    page) bytes on both sides, so Strata's kernel runs with page-first offsets on both sides (strata_restore_pf_pf): one
    item per block looping over its layers, as in the default layout, with the destination block contiguous. Returns
    False (caller copies the usual way) when the copies do not have that form."""
    if PACKED_LAYERS is None or len(sizes_np) == 0:
        return False
    n_layers, page = PACKED_LAYERS
    row = n_layers * page
    if not (np.asarray(sizes_np) == row).all():
        return False
    s0 = np.ascontiguousarray(src_np).astype(np.int64)
    d0 = np.ascontiguousarray(dst_np).astype(np.int64)
    sb, db = int(s0.min()), int(d0.min())
    if ((s0 - sb) % row).any() or ((d0 - db) % row).any():
        return False
    n = len(s0)
    idx = torch.from_numpy(np.concatenate([(s0 - sb) // row, (d0 - db) // row])).pin_memory()
    gidx = torch.empty(idx.numel(), dtype=torch.int64, device=torch.cuda.current_device())
    gidx.copy_(idx, non_blocking=True)
    keep.extend((idx, gidx))
    rc = _strata_fn("strata_restore_pf_pf")(sb, db, gidx.data_ptr(), gidx.data_ptr() + 8 * n, n, n_layers, page, row,
                                            row, block_quota, warps, stream.cuda_stream)
    if rc:
        raise RuntimeError(f"strata kernel launch failed (cudaError {rc})")
    return True


def _strata_load(src_np: np.ndarray, dst_np: np.ndarray, n_blocks: int, plan, stream, block_quota: int,
                 warps: int, keep: list) -> bool:
    """Enqueue a CPU->GPU load on the current (transfer) stream as one launch of Strata's kernel. src_np/dst_np hold the
    load's layer-major copy list, so their first n_blocks entries are each block's CPU row and layer-0 GPU page. The
    kernel addresses rows as src_base + row x (layers x page) + layer x page and pages as dst_base + layer x layer
    stride + block x page; returns False (caller copies the usual way) when the addresses do not fit that form."""
    n_layers, page, _, layer_stride = plan
    row = n_layers * page
    s0 = np.ascontiguousarray(src_np[:n_blocks]).astype(np.int64)
    d0 = np.ascontiguousarray(dst_np[:n_blocks]).astype(np.int64)
    sb, db = int(s0.min()), int(d0.min())
    if ((s0 - sb) % row).any() or ((d0 - db) % page).any():
        return False
    idx = torch.from_numpy(np.concatenate([(s0 - sb) // row, (d0 - db) // page])).pin_memory()
    gidx = torch.empty(idx.numel(), dtype=torch.int64, device=torch.cuda.current_device())
    gidx.copy_(idx, non_blocking=True)
    keep.extend((idx, gidx))
    rc = _strata_fn()(sb, db, gidx.data_ptr(), gidx.data_ptr() + 8 * n_blocks, n_blocks, n_layers, page, row,
                      layer_stride, block_quota, warps, stream.cuda_stream)
    if rc:
        raise RuntimeError(f"strata kernel launch failed (cudaError {rc})")
    return True


class SingleDirectionOffloadingHandler:
    """
    Handles transfers for a single direction, either CPU->GPU or GPU->CPU.
    Transfers are guaranteed to be executed in order of their submission.
    Each transfer uses a unique CUDA stream, and its stream will start
    executing only after the streams of previous transfers have finished.
    """

    def __init__(
        self,
        gpu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        blocks_per_chunk: int,
        layer_refs_per_group: list[list[CanonicalKVCacheRef]],
        gpu_to_cpu: bool,
        canonical_layout: bool = False,
    ):
        """
        Initialize a SingleDirectionOffloadingHandler.

        Args:
            gpu_tensors: list of GPU KV cache tensors.
                Each of shape (num_gpu_blocks, gpu_page_size_bytes) with dtype int8.
            cpu_tensors: list of CPU KV cache tensors.
                Each of shape (num_cpu_chunks, cpu_page_size_bytes) with dtype int8.
                Order should match gpu_tensors.
            layer_refs_per_group: list of CanonicalKVCacheRef per group.
            gpu_to_cpu: if True, transfer from GPU to CPU; otherwise CPU to GPU.
            canonical_layout: if True, CPU pages use the canonical layout
                described by the refs' mappings.
        """
        assert len(gpu_tensors) == len(cpu_tensors)
        assert len(gpu_tensors) > 0

        canonical_bytes_per_block = (
            _canonical_block_sizes(layer_refs_per_group, len(gpu_tensors))
            if canonical_layout
            else None
        )

        # assert input tensors are as expected
        for t_idx, (gpu_tensor, cpu_tensor) in enumerate(zip(gpu_tensors, cpu_tensors)):
            assert gpu_tensor.dtype == torch.int8
            assert gpu_tensor.ndim == 2
            assert gpu_tensor.is_cuda or gpu_tensor.is_xpu
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
            _, gpu_page_size = gpu_tensor.shape
            _, cpu_page_size = cpu_tensor.shape
            if canonical_bytes_per_block is not None:
                assert (
                    cpu_page_size == canonical_bytes_per_block[t_idx] * blocks_per_chunk
                )
            else:
                assert cpu_page_size == gpu_page_size * blocks_per_chunk

        self.src_tensors: list[torch.Tensor] = (
            gpu_tensors if gpu_to_cpu else cpu_tensors
        )
        self.dst_tensors: list[torch.Tensor] = (
            cpu_tensors if gpu_to_cpu else gpu_tensors
        )
        self.gpu_to_cpu: bool = gpu_to_cpu
        self.layer_refs_per_group = layer_refs_per_group
        self._ref_ends: list[tuple[int, int, int]] | None = None
        self._swap_blocks_batch = _select_swap_blocks_fn(
            layer_refs_per_group, gpu_to_cpu
        )
        # aris/layout-pacing: Triton UVA copy usable for any page size when the
        # control setting asks for it ("triton<k>", k = number of programs/SMs)
        _pages = [r.page_size_bytes for g in layer_refs_per_group for r in g]
        self._triton_fn = (
            functools.partial(
                swap_blocks_batch,
                bytes_per_chunk=min(triton.next_power_of_2(max(_pages)), 8192),
            )
            if HAS_TRITON and not gpu_to_cpu and _pages and all(x % 8 == 0 for x in _pages)
            and not current_platform.is_rocm() and not current_platform.is_xpu()
            else None
        )

        # GPU blocks may be smaller
        # cpu_page_size = gpu_page_size * blocks_per_chunk.
        self.src_blocks_per_chunk = 1 if self.gpu_to_cpu else blocks_per_chunk
        self.dst_blocks_per_chunk = blocks_per_chunk if self.gpu_to_cpu else 1

        # Per (group, ref) static copy plans for the canonical layout
        self._canonical_copy_plans: list[list[CopyPlan]] | None = (
            [
                [_build_copy_plan(ref, gpu_to_cpu) for ref in layer_refs]
                for layer_refs in layer_refs_per_group
            ]
            if canonical_layout
            else None
        )
        self._fill_group_ops = (
            self._fill_canonical_ops if canonical_layout else self._fill_direct_ops
        )
        # Reusable per-block base-pointer scratch for the canonical fill,
        # sized to the largest possible group (grown on demand)
        num_scratch_blocks = gpu_tensors[0].shape[0] if canonical_layout else 0
        self._scratch_bases_src = np.empty(num_scratch_blocks, dtype=np.uint64)
        self._scratch_bases_dst = np.empty(num_scratch_blocks, dtype=np.uint64)

        # Step-synchronous pacing of CPU->GPU loads (aris/layout-pacing).
        # A DMA load that keeps the H2D copy engine busy starves the model
        # runner's small per-step H2D input copies until it drains, so decode
        # stalls for the whole load. With pacing, at most one chunk of at most
        # VLLM_KV_LOAD_PACE_BYTES is in flight; the next chunk is submitted
        # from get_finished(), i.e. once per engine step after the forward
        # launch. VLLM_KV_LOAD_PACE_FILE (optional) holds the byte budget and
        # is re-read when it changes. 0 disables pacing.
        self._pace_bytes = int(os.environ.get("VLLM_KV_LOAD_PACE_BYTES", "0"))
        self._pace_file = os.environ.get("VLLM_KV_LOAD_PACE_FILE") or None
        self._pace_file_mtime = -1.0
        self._pace_last_event: torch.Event | None = None
        # queue mode ("ctrlq:<cap>:<chunk>"): keep at most <cap> descriptors
        # submitted-but-unfinished, submitting chunks of <chunk> descriptors,
        # so cuMemcpyBatchAsync never waits for queue space (returns quickly)
        # while the copy engine always has work.
        self._q_chunks: deque = deque()
        # "dma" (stock path forced onto cuMemcpyBatchAsync) and the "D" queue flag force the copy-engine path even
        # for pages below THRESHOLD_BYTES, where vLLM would pick the Triton kernel (small-fragment comparison).
        self._q_dma = False
        # "B" queue flag (use with "s"): a load that arrives while another load is still in flight is copied at once
        # by the SM copy kernel (shape P:W:J from the 5th-7th fields, default 2:4:4) instead of queueing behind it.
        self._q_route = False
        self._q_route_pwj = (2, 4, 4)
        # "p" queue flag (130): loads that _pitched_plan accepts go as pitched 2D copies (one per block) in
        # chunks of <chunk> // layers blocks, at most <cap> descriptor equivalents in flight.
        self._q_pitched = False
        # "o" queue flag (137 K2): loads that _pitched_plan accepts keep their copies but go block by block (all
        # layers of one block, then the next), so the host reads each CPU row in order instead of jumping a row per
        # copy. The transfer path is logged as "blockq:<blocks>".
        self._q_order = False
        # staged load (132): rows per staging half, scatter kernel programs / warps / jobs per step, buffers
        self._stage_blocks, self._stage_P, self._stage_W, self._stage_J = 0, 16, 4, 4
        self._stage_buf: torch.Tensor | None = None
        self._stage_stream = None
        self._stage_warm: tuple | None = None
        # E2: "s" flag on ctrlstage = SRPT between staged restores (_StageQueue); fallback = loads in that mode that
        # could not be staged (submitted after every queued staged half, logged per transfer)
        self._stage_srpt = False
        # 137 K1: "h" flag on ctrlstage = the scatter stream gets the highest priority (with P = 2 per SM, the
        # engine-free bundle's "burst" variant)
        self._stage_hp = False
        # 243: "g" flag on ctrlstage = stores by gather-then-DMA (_staged_store); the store handler's own buffers
        self._stage_gather = False
        self._store_skip = False      # 243: "nostore" / ctrlstage "z" (see _mode)
        self._gather_stream = None
        self._gather_warm: tuple | None = None
        self._sq = _StageQueue()
        self._sq_used = False
        self._sq_fallback = 0
        # Strata kernel restore (133): CUDA blocks and warps per block (SGLang default 2 x 32)
        self._strata_bq, self._strata_nw = 2, 32
        # adaptive mode (budget < 0, e.g. -80): chunk = 0.80 x link bytes/s x
        # recent engine step time, step time = EWMA of the interval between
        # get_finished() calls (one per engine step); intervals under 5 ms are
        # idle spins (no forward) and count as 50 ms (load at full speed).
        self._pace_bw = float(os.environ.get("VLLM_KV_LOAD_PACE_BW", "12e9"))
        self._pace_step_s = 0.05
        self._pace_last_call: float | None = None
        # VLLM_KV_XFER_LOG (optional): append one JSON line per finished
        # transfer (wall-clock submit/detect time, bytes, GPU time) and one per
        # gap of > 100 ms between get_finished() calls of the load handler
        # (an engine step that took that long), to line up client-side
        # inter-token gaps with KV loads.
        # 138 batch 113 (A100 debug): VLLM_KV_SQ_DEBUG=<path> logs every staged SRPT job when it finishes: host times of
        # its creation, of the first pump that saw its ready event (table upload and compute barrier done), of its first
        # half; GPU time from the transfer's start event to ready; the stream the transfer stream waited on.
        sq_dbg = os.environ.get("VLLM_KV_SQ_DEBUG")
        self._sq_dbg = open(sq_dbg, "a", buffering=1) if sq_dbg else None
        xfer_log = os.environ.get("VLLM_KV_XFER_LOG")
        self._xfer_log = open(xfer_log, "a", buffering=1) if xfer_log else None
        # VLLM_KV_GPU_LOG (optional, no extra thread): one JSON line per finished
        # transfer with the wall-clock time of the submit call and its return,
        # and the GPU start/end events on the wall clock (via a reference event).
        gpu_log = os.environ.get("VLLM_KV_GPU_LOG")
        self._gpu_log = open(gpu_log, "a", buffering=1) if gpu_log else None
        self._gpu_ref: tuple[torch.Event, float] | None = None
        self._gpu_ref_next: tuple[torch.Event, float] | None = None
        if self._gpu_log is not None:
            ref = torch.Event(enable_timing=True)
            ref.record()
            ref.synchronize()
            self._gpu_ref = (ref, time.time())
            # re-anchored every 20 s on an idle stream while no transfer is in flight (timer drift)
            self._gpu_ref_stream = torch.cuda.Stream()
        self._xfer_dir = "store" if gpu_to_cpu else "load"
        self._xfer_last_call: float | None = None
        # queue-mode flags ("ctrlq:<cap>:<chunk>:<flags>"): 't' = a pump thread
        # refills the queue every 0.5 ms instead of once per engine step;
        # 's' = shortest remaining load first (preemptive at chunk
        # boundaries), loads no longer wait for the previous load, and
        # finished loads are reported out of order; 'b' (218) = only the pump
        # thread submits, and it holds self._lock only to pick and record a
        # chunk, not during the driver call (implies 't').
        self._q_thread = False
        self._q_srpt = False
        self._q_bgonly = False
        # wait() checks (logged per transfer in VLLM_KV_GPU_LOG): calls that found
        # unsubmitted loads (the old wait() force-submitted all of them past the
        # queue cap), calls that had to submit a requested load, and the largest
        # number of queue-mode descriptors in flight.
        self._wait_unsubmitted = 0
        self._wait_drains = 0
        self._q_inflight_max = 0
        # VLLM_KV_VERIFY_SAMPLES=n (debug): when a load finishes, copy n random
        # descriptors of its GPU destination back to the host and compare them
        # byte for byte with the CPU source (logged as verify_n / verify_bad).
        self._verify_n = int(os.environ.get("VLLM_KV_VERIFY_SAMPLES", "0"))
        self._verify_last = (0, 0)
        # "evq:<n>" (explicit-event bounded DMA baseline) and "ipc" (separate loader process)
        self._evq_n = 4096
        self._evq_inflight: deque = deque()
        self._evq_last_hook = 0.0
        self._ipc = None
        # "ctrlauto": protected DMA (1a + 1b + 1c) with a per-load switch to the SM copy kernel from the startup
        # calibration table (VLLM_KV_AUTO_CALIB=1)
        self._auto = None
        self._auto_on = False
        if not gpu_to_cpu and os.environ.get("VLLM_KV_AUTO_CALIB") == "1" and self._triton_fn is not None:
            from vllm.v1.kv_offload.cpu.auto_select import AutoTable
            self._auto = AutoTable(max(_pages), self._triton_fn.keywords["bytes_per_chunk"])
            logger.info("aris auto calibration: %s", json.dumps(self._auto.summary()))
        self._lock = threading.RLock()
        self._bg: threading.Thread | None = None
        self._bg_device = torch.cuda.current_device() if torch.cuda.is_available() else None
        if self._xfer_log is not None:
            self._start_bg()

        # job_id -> event
        self._transfer_events: dict[int, torch.Event] = {}
        # queue of transfers (job_id, stream, event)
        self._transfers: deque[Transfer] = deque()
        self._lw_inflight: deque = deque()
        # list of CUDA streams available for re-use
        self._stream_pool: list[torch.cuda.Stream] = []
        # list of CUDA events available for re-use
        self._event_pool: list[torch.Event] = []
        # list of pinned descriptor buffer sets available for re-use
        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _estimate_max_copy_ops(self, group_sizes: Sequence[int]) -> int:
        """Upper bound on the number of copy descriptors for a transfer.

        Exact for the direct layout. The canonical path may fill fewer:
        writer rotation later drops the blocks this rank does not write."""
        num_copy_ops = 0
        for g_idx, (group_size, layer_refs) in enumerate(
            zip(group_sizes, self.layer_refs_per_group)
        ):
            if self._canonical_copy_plans is None:
                num_copy_ops += group_size * len(layer_refs)
            else:
                num_copy_ops += group_size * sum(
                    plan.num_frags for plan in self._canonical_copy_plans[g_idx]
                )
        return num_copy_ops

    def _fill_direct_ops(
        self,
        g_idx: int,
        group_src: np.ndarray,
        group_dst: np.ndarray,
        group_size: int,
        src_skip_count: int,
        dst_skip_count: int,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the direct (worker-private)
        layout: one whole-page copy per (block, ref).

        Returns (op_idx past the filled descriptors, bytes added)."""
        num_bytes = 0
        for r_idx, data_ref in enumerate(self.layer_refs_per_group[g_idx]):
            t_idx = data_ref.tensor_idx
            end_idx = op_idx + group_size

            compute_sub_block_ptrs(
                group_src,
                self.src_blocks_per_chunk,
                all_src[op_idx:end_idx],
                self.src_tensors[t_idx],
                skip_count=src_skip_count,
            )
            compute_sub_block_ptrs(
                group_dst,
                self.dst_blocks_per_chunk,
                all_dst[op_idx:end_idx],
                self.dst_tensors[t_idx],
                skip_count=dst_skip_count,
            )

            all_sizes[op_idx:end_idx] = data_ref.page_size_bytes
            num_bytes += group_size * data_ref.page_size_bytes
            op_idx = end_idx
            if self._ref_ends is not None:
                self._ref_ends.append((g_idx, r_idx, op_idx))
        return op_idx, num_bytes

    def _fill_canonical_ops(
        self,
        g_idx: int,
        group_src: np.ndarray,
        group_dst: np.ndarray,
        group_size: int,
        src_skip_count: int,
        dst_skip_count: int,
        all_src: np.ndarray,
        all_dst: np.ndarray,
        all_sizes: np.ndarray,
        op_idx: int,
    ) -> tuple[int, int]:
        """Fill one group's copy descriptors for the canonical layout:
        scatter each block through the ref's precomputed CopyPlan, keeping
        only the blocks this rank writes.

        Returns (op_idx past the filled descriptors, bytes added)."""
        assert self._canonical_copy_plans is not None
        # Zero-copy reinterpretation for pointer arithmetic: uint64 and the
        # buffers' int64 are bit-equivalent for addresses
        all_src_u64 = all_src.view(np.uint64)
        all_dst_u64 = all_dst.view(np.uint64)
        if group_size > len(self._scratch_bases_src):
            self._scratch_bases_src = np.empty(group_size, dtype=np.uint64)
            self._scratch_bases_dst = np.empty(group_size, dtype=np.uint64)

        num_bytes = 0
        for r_idx, (plan, data_ref) in enumerate(
            zip(self._canonical_copy_plans[g_idx], self.layer_refs_per_group[g_idx])
        ):
            if plan.num_frags == 0:
                if self._ref_ends is not None:
                    self._ref_ends.append((g_idx, r_idx, op_idx))
                continue
            t_idx = data_ref.tensor_idx

            # 1. Base byte pointer of every block on each side
            block_bases_src = self._scratch_bases_src[:group_size]
            block_bases_dst = self._scratch_bases_dst[:group_size]
            compute_sub_block_ptrs(
                group_src,
                self.src_blocks_per_chunk,
                block_bases_src,
                self.src_tensors[t_idx],
                skip_count=src_skip_count,
            )
            compute_sub_block_ptrs(
                group_dst,
                self.dst_blocks_per_chunk,
                block_bases_dst,
                self.dst_tensors[t_idx],
                skip_count=dst_skip_count,
            )

            # 2. On store, keep only the blocks this rank is elected to write
            mapping = data_ref.mapping
            assert mapping is not None
            if self.gpu_to_cpu and mapping.num_writers > 1:
                block_bases_src, block_bases_dst = self._filter_writer_blocks(
                    block_bases_src,
                    block_bases_dst,
                    mapping,
                    group_dst,
                    group_size,
                    dst_skip_count,
                )
            num_active_blocks = len(block_bases_src)

            # 3. Expand (block base + fragment offset) into one descriptor
            #    per (block, fragment), writing straight into the descriptor
            #    buffers: reshaping a contiguous 1D slice is a view, so the
            #    broadcasts below allocate nothing
            end_idx = op_idx + num_active_blocks * plan.num_frags
            np.add(
                block_bases_src[:, None],
                plan.frag_offsets_src[None, :],
                out=all_src_u64[op_idx:end_idx].reshape(
                    num_active_blocks, plan.num_frags
                ),
            )
            np.add(
                block_bases_dst[:, None],
                plan.frag_offsets_dst[None, :],
                out=all_dst_u64[op_idx:end_idx].reshape(
                    num_active_blocks, plan.num_frags
                ),
            )
            all_sizes[op_idx:end_idx].reshape(num_active_blocks, plan.num_frags)[:] = (
                plan.frag_sizes
            )
            num_bytes += num_active_blocks * plan.total_bytes
            op_idx = end_idx
            if self._ref_ends is not None:
                self._ref_ends.append((g_idx, r_idx, op_idx))
        return op_idx, num_bytes

    def _filter_writer_blocks(
        self,
        block_bases_src: np.ndarray,
        block_bases_dst: np.ndarray,
        mapping: CanonicalPageMapping,
        group_dst: np.ndarray,
        group_size: int,
        dst_skip_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep only the blocks this rank writes: replicated ranks take turns
        writing shared canonical pages, keyed by the rank-consistent CPU-side
        canonical page id."""
        cpu_page_ids = _canonical_page_ids(
            group_dst,
            self.dst_blocks_per_chunk,
            group_size,
            dst_skip_count,
        )
        writer_mask = cpu_page_ids % mapping.num_writers == mapping.writer_index
        return block_bases_src[writer_mask], block_bases_dst[writer_mask]

    def transfer_async(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: LoadStoreSpec,
        layerwise: bool = False,
    ) -> bool:
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        layerwise = layerwise and not self.gpu_to_cpu
        lw_async = layerwise == "async"
        self._ref_ends = [] if layerwise else None
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        num_src_blocks = len(src_blocks)
        num_dst_blocks = len(dst_blocks)
        xdir = "d2h" if self.gpu_to_cpu else "h2d"
        if _nvtx.ON:
            torch.cuda.nvtx.range_push(f"kv_prepare {xdir} job={job_id} blocks={num_dst_blocks} B={_nvtx.cur_bid()}")

        # There are 2 types of transfers:
        # 1. GPU -> CPU
        # 2. CPU -> GPU
        #
        # transfers are also to CPU chunks, EXCEPT MAYBE for the first and last chunk.
        # i.e. the first and last CPU chunks in src_blocks can match against
        # a smaller (byte-wise) set of GPU blocks in dst_blocks.
        # In such cases, we may need to skip some gpu-sized sub-blocks,
        # and start reading/writing from the middle of the first CPU chunk.
        # If we have multiple KV cache groups (when using HMA with hybrid models),
        # we may have a partial first/last CPU chunk per each group.
        # The group_sizes parameter encodes the size of each group of blocks
        # in the GPU dst_blocks.
        # If group_sizes is None, we assume all blocks belong to a single group.
        # The logical_offset parameter maps each group of blocks to its logical
        # offset inside the request, counting in GPU blocks.
        # This allows us to find the correct starting position
        # in the matching first CPU chunk.

        # extract group_sizes from the GPU spec
        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes = gpu_spec.group_sizes
        assert len(group_sizes) == len(self.layer_refs_per_group)

        # extract block indices from the GPU spec
        block_indices = gpu_spec.block_indices
        assert len(block_indices) == len(self.layer_refs_per_group)

        num_copy_ops = self._estimate_max_copy_ops(group_sizes)

        # reuse a pooled buffer set, growing it if this transfer needs more room
        batch_src, batch_dst, batch_sizes = (
            self._buffer_pool.pop()
            if self._buffer_pool
            else _new_descriptor_buffers(num_copy_ops)
        )
        if batch_src.numel() < num_copy_ops:
            batch_src, batch_dst, batch_sizes = _new_descriptor_buffers(num_copy_ops)

        src = batch_src[:num_copy_ops]
        dst = batch_dst[:num_copy_ops]
        sizes = batch_sizes[:num_copy_ops]
        all_src = src.numpy()
        all_dst = dst.numpy()
        all_sizes = sizes.numpy()

        src_offset = 0
        dst_offset = 0
        op_idx = 0
        # count total number of bytes copied
        num_transfer_bytes = 0
        for g_idx, (group_size, block_idx) in enumerate(
            zip(group_sizes, block_indices)
        ):
            if group_size == 0:
                continue

            src_logical_blocks_to_skip = block_idx % self.src_blocks_per_chunk
            dst_logical_blocks_to_skip = block_idx % self.dst_blocks_per_chunk
            src_logical_blocks_count = group_size + src_logical_blocks_to_skip
            dst_logical_blocks_count = group_size + dst_logical_blocks_to_skip

            dst_blocks_count = cdiv(dst_logical_blocks_count, self.dst_blocks_per_chunk)
            dst_end_offset = dst_offset + dst_blocks_count
            assert dst_end_offset <= num_dst_blocks

            src_blocks_count = cdiv(src_logical_blocks_count, self.src_blocks_per_chunk)
            src_end_offset = src_offset + src_blocks_count
            assert src_end_offset <= num_src_blocks

            op_idx, group_bytes = self._fill_group_ops(
                g_idx,
                group_src=src_blocks[src_offset:src_end_offset],
                group_dst=dst_blocks[dst_offset:dst_end_offset],
                group_size=group_size,
                src_skip_count=src_logical_blocks_to_skip,
                dst_skip_count=dst_logical_blocks_to_skip,
                all_src=all_src,
                all_dst=all_dst,
                all_sizes=all_sizes,
                op_idx=op_idx,
            )
            num_transfer_bytes += group_bytes

            src_offset = src_end_offset
            dst_offset = dst_end_offset

        assert src_offset == num_src_blocks
        assert dst_offset == num_dst_blocks
        # Writer rotation may skip non-writer blocks, leaving op_idx below
        # the sized upper bound
        assert op_idx <= num_copy_ops
        ops_raw = op_idx
        if _COALESCE and op_idx > 1 and not layerwise:
            op_idx = _coalesce_descriptors(all_src, all_dst, all_sizes, op_idx)
        src = src[:op_idx]
        dst = dst[:op_idx]
        sizes = sizes[:op_idx]
        if _nvtx.ON:
            torch.cuda.nvtx.range_pop()

        stream = (
            self._stream_pool.pop() if self._stream_pool else current_platform.Stream()
        )
        start_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )
        end_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

        # Stores must wait for the model to finish writing the KV they read.
        # Loads must wait for pending writes (including zeroing) to their
        # destination blocks: the scheduler's _skip_zero_block_ids only edits
        # the step being scheduled and cannot retract zeroing shipped in an
        # earlier step for a since-reallocated block; with async scheduling
        # nothing else orders that zeroing against this copy.
        if self.gpu_to_cpu:
            # 243: stores stay stock except under "ctrlstage:...:g", where a store whose CPU rows hold each block's
            # pages contiguously goes as gather-then-DMA (_staged_store); one that cannot counts as stage_fallback
            smode = self._mode()[0] if self._pace_file is not None else "stock"
            store_skip = op_idx > 0 and self._store_skip
            store_gather = (op_idx > 0 and not store_skip and not layerwise and not _COALESCE and HAS_TRITON
                            and smode == "stage" and self._stage_gather and self._stage_blocks > 0)
            gplan = (_pitched_plan(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], num_src_blocks)
                     if store_gather else None)
            if store_gather and not (gplan is not None and gplan[3] == gplan[1] and gplan[1] % 8 == 0):
                store_gather = False
                self._sq_fallback += 1
            mode, val = "stock", 0
        else:
            store_skip, store_gather, gplan = False, False, None
            mode, val = self._mode()
        if not self.gpu_to_cpu and job_id in FREE_LOAD_JOBS:
            FREE_LOAD_JOBS.discard(job_id)
            mode, val = "free", 0   # aris 209 run3: this request is a GPU hit by the run's rule; no copy
        split = getattr(self, "_split", 1) if not self.gpu_to_cpu and mode != "free" else 1
        if split > 1 and op_idx > 0 and not layerwise:
            pieces = _split_descriptors(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], split)
            need = op_idx * split
            i = next((i for i, b in enumerate(self._buffer_pool) if b[0].numel() >= need), None)
            big = self._buffer_pool.pop(i) if i is not None else _new_descriptor_buffers(need)
            self._buffer_pool.append((batch_src, batch_dst, batch_sizes))
            batch_src, batch_dst, batch_sizes = big
            op_idx = need
            src, dst, sizes = batch_src[:op_idx], batch_dst[:op_idx], batch_sizes[:op_idx]
            all_src, all_dst, all_sizes = src.numpy(), dst.numpy(), sizes.numpy()
            all_src[:], all_dst[:], all_sizes[:] = pieces
        cur_stream = current_platform.current_stream()
        if self.gpu_to_cpu or "w" not in _io_flags.flags():
            stream.wait_stream(cur_stream)
            if _nvtx.TRACE and not self.gpu_to_cpu:
                _nvtx.mark(f"restore_fence J={job_id} B={_nvtx.cur_bid()} stream={stream.stream_id} "
                           f"src_stream={cur_stream.stream_id}")
        # E2: decide here whether this load is a staged SRPT job. Any other load that comes while staged SRPT work
        # exists (a fallback in that mode, or any load after the control changed) is ordered after every staged half:
        # the queued staged jobs are submitted first (so no end event is waited on before it is recorded), and the
        # load waits for the end of the scatter stream (the last transfer's end event may not be the last scatter).
        t_stage = time.time()   # a staged load's submit time starts before its plan, as before E2
        splan = (
            _pitched_plan(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], num_dst_blocks)
            if mode == "stage" and op_idx > 0 and not layerwise and not _COALESCE else None
        )
        stage_ok = splan is not None and splan[2] == splan[1] and self._stage_blocks > 0
        stage_srpt = stage_ok and self._stage_srpt
        if mode == "stage" and self._stage_srpt and op_idx > 0 and not stage_ok:
            self._sq_fallback += 1
        if not stage_srpt and self._sq_used:
            with self._lock:
                if self._sq.pending():
                    self._pump_stage(force=True)
            if self._stage_stream is not None:
                tail = torch.Event()
                tail.record(self._stage_stream)
                stream.wait_event(tail)
        srpt = (mode == "queue" and self._q_srpt) or stage_srpt
        if self._transfers and not srpt:
            last_transfer: Transfer = self._transfers[-1]
            last_event = last_transfer.end_event
            # assure job will start only after the previous one completes
            stream.wait_event(last_event)
        # CPU->GPU reads from host pinned memory, which is never written
        # by a concurrent GPU stream, so CU_MEMCPY_SRC_ACCESS_ORDER_ANY is
        # safe and lets the driver pipeline source reads. GPU->CPU reads
        # from the live GPU KV cache, which the compute stream keeps
        # writing; we must keep STREAM ordering so source reads are gated
        # by the transfer stream's wait_stream(compute) barrier.
        is_src_access_order_any = not self.gpu_to_cpu
        paced = mode in ("pace", "pace_in", "adapt", "queue", "evq") and op_idx > 0 and not layerwise
        use_ipc = mode == "ipc" and not self.gpu_to_cpu and op_idx > 0 and not layerwise
        layer_groups = None
        if lw_async:
            layer_groups, prev = [], 0
            for g_idx, r_idx, end in self._ref_ends:
                name = REF_LAYER_NAMES[g_idx][r_idx]
                if layer_groups and layer_groups[-1][0] == name and layer_groups[-1][2] == prev:
                    layer_groups[-1][2] = end
                else:
                    layer_groups.append([name, prev, end])
                prev = end
        fn = self._swap_blocks_batch
        if mode == "dma":
            fn = ops.swap_blocks_batch
        elif mode == "triton" and self._triton_fn is not None and not layerwise:
            _sbt.NUM_SMS = val
            fn = self._triton_fn
        elif mode in ("tritonx", "tritongc") and self._triton_fn is not None and not layerwise:
            fn = functools.partial(
                _sbt.swap_blocks_batch_j,
                bytes_per_chunk=self._triton_fn.keywords["bytes_per_chunk"],
                P=val[0], W=val[1], J=val[2], green=mode == "tritongc", cache=len(val) > 3 and bool(val[3]),
            )
        route_sm = (
            mode == "queue" and self._q_route and self._triton_fn is not None and not layerwise and op_idx > 0
            and any(not (t.submitted and t.end_event.query()) for t in self._transfers)
        )
        if route_sm:
            paced = False
            fn = functools.partial(
                _sbt.swap_blocks_batch_j,
                bytes_per_chunk=self._triton_fn.keywords["bytes_per_chunk"],
                P=self._q_route_pwj[0], W=self._q_route_pwj[1], J=self._q_route_pwj[2], green=False,
            )
        auto_sm = (
            mode == "queue" and self._auto_on and self._auto is not None and self._triton_fn is not None
            and not layerwise and op_idx > 0 and self._auto.choose(op_idx) == "sm"
        )
        if auto_sm:
            paced = False
            fn = functools.partial(
                _sbt.swap_blocks_batch_j,
                bytes_per_chunk=self._triton_fn.keywords["bytes_per_chunk"],
                P=self._auto.shape[0], W=4, J=self._auto.shape[1], green=False,
            )
        t_call = t_stage if mode == "stage" else time.time()   # before the copy call (a large batch call blocks)
        pitched_path = ""
        stage_keep = None
        stage_job = None
        strata_keep: list = []
        qplan = (
            _pitched_plan(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], num_dst_blocks)
            if paced and mode == "queue" and self._q_pitched and not self.gpu_to_cpu and not _COALESCE
            and not self._q_dma
            else None
        )
        if qplan is not None:
            pitched_path = "pitched2d:%d:q" % num_dst_blocks
        elif (paced and mode == "queue" and self._q_order and split == 1 and not self.gpu_to_cpu
                and not _COALESCE):
            oplan = _pitched_plan(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], num_dst_blocks)
            if oplan is not None:
                perm = np.arange(op_idx).reshape(oplan[0], num_dst_blocks).T.ravel()
                for arr in (all_src, all_dst, all_sizes):
                    arr[:op_idx] = arr[:op_idx][perm]
                pitched_path = "blockq:%d" % num_dst_blocks
        with current_platform.stream(stream):
            start_event.record(stream)
            if lw_async:
                pass  # layers are submitted by the background thread (_pump_layers)
            elif layerwise:
                # one copy batch per ref (= per KV-cache layer), an event after each
                prev = 0
                for g_idx, r_idx, end in self._ref_ends:
                    if end > prev:
                        fn(
                            src[prev:end],
                            dst[prev:end],
                            sizes[prev:end],
                            is_src_access_order_any=is_src_access_order_any,
                        )
                    ev = torch.Event()
                    ev.record(stream)
                    LAYER_EVENTS.setdefault(REF_LAYER_NAMES[g_idx][r_idx], []).append(ev)
                    prev = end
            elif use_ipc:
                if self._ipc is None:
                    from vllm.v1.kv_offload.cpu.ipc_loader import IpcLoaderClient
                    r = _IPC_REGION
                    assert r is not None and r.fd is not None, "ipc baseline needs the shared CPU region"
                    self._ipc = IpcLoaderClient(self.dst_tensors, r._base.data_ptr(), r.total_size_bytes, r.fd,
                                                torch.cuda.current_device())
                self._event_pool.append(end_event)   # replaced by the interprocess event below
                end_event = self._ipc.submit(job_id, all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], stream)
            elif mode in ("ideal", "free") and not self.gpu_to_cpu and op_idx > 0:
                pitched_path = mode   # aris 209: no copy; the end event recorded below marks the load done
            elif op_idx > 0 and not paced:
                if _nvtx.ON:
                    torch.cuda.nvtx.range_push(
                        f"kv_submit {xdir} job={job_id} ops={op_idx} bytes={num_transfer_bytes} mode={mode} "
                        f"B={_nvtx.cur_bid()} stream={stream.stream_id}")
                plan = splan if mode == "stage" else (
                    _pitched_plan(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], num_dst_blocks)
                    if (_PITCHED or mode == "strata") and not self.gpu_to_cpu and not _COALESCE
                    and fn is self._swap_blocks_batch
                    else None
                )
                if store_skip:
                    pitched_path = "nostore"   # 243: no copy; the end event recorded below marks the store done
                elif store_gather:
                    row = gplan[0] * gplan[1]
                    dev = self.src_tensors[0].device
                    if self._stage_buf is None or self._stage_buf.numel() < 2 * self._stage_blocks * row:
                        torch.cuda.synchronize()   # earlier stores may still read the old buffer (control changed)
                        self._stage_buf = torch.empty(2 * self._stage_blocks * row, dtype=torch.uint8, device=dev)
                    if self._gather_stream is None:
                        self._gather_stream = torch.cuda.Stream(device=dev)
                    stage_keep = []
                    n_half, n_dma = _staged_store(src, all_dst, op_idx, num_src_blocks, gplan, stream,
                                                  self._gather_stream, end_event, self._stage_buf, self._stage_blocks,
                                                  self._stage_P, self._stage_W, self._stage_J, stage_keep)
                    pitched_path = "gather:%d:%d" % (n_half, n_dma)
                elif (mode == "strata" and plan is not None and plan[2] == plan[1]
                        and _strata_load(all_src, all_dst, num_dst_blocks, plan, stream, self._strata_bq,
                                         self._strata_nw, strata_keep)):
                    pitched_path = "strata:%d:%d" % (self._strata_bq, self._strata_nw)
                elif (mode == "strata" and plan is None and not self.gpu_to_cpu and not _COALESCE
                        and fn is self._swap_blocks_batch
                        and _strata_load_packed(all_src[:op_idx], all_dst[:op_idx], all_sizes[:op_idx], stream,
                                                self._strata_bq, self._strata_nw, strata_keep)):
                    pitched_path = "strata_pf:%d:%d" % (self._strata_bq, self._strata_nw)   # 135: BLHNC
                elif mode == "stage" and stage_ok:
                    row = plan[0] * plan[1]
                    if self._stage_buf is None or self._stage_buf.numel() < 2 * self._stage_blocks * row:
                        if self._sq_used:
                            # staged SRPT halves may still use the old buffer: submit them all and let them finish
                            with self._lock:
                                self._pump_stage(force=True)
                            torch.cuda.synchronize()
                        self._stage_buf = torch.empty(2 * self._stage_blocks * row, dtype=torch.uint8,
                                                      device=self.dst_tensors[0].device)
                    prio = -1 if self._stage_hp else 0
                    if self._stage_stream is not None and self._stage_stream.priority != prio and not self._sq_used:
                        self._stage_stream.synchronize()   # the control changed: the old stream's scatters finish
                        self._stage_stream = None
                    if self._stage_stream is None:
                        self._stage_stream = torch.cuda.Stream(device=self.dst_tensors[0].device, priority=prio)
                    stage_keep = []
                    if stage_srpt:
                        # E2: upload the destination table on the transfer stream and queue the job; the halves are
                        # submitted by _pump_stage (here once below, then the background thread)
                        dst_tab = torch.empty(op_idx, dtype=torch.int64, device=self._stage_buf.device)
                        _tab_src = dst[:op_idx].view(torch.int64)
                        if not _ctrl_uva.table_upload(dst_tab, _tab_src):
                            dst_tab.copy_(_tab_src, non_blocking=True)
                        dst_tab.record_stream(self._stage_stream)
                        ready = torch.Event(enable_timing=self._sq_dbg is not None)
                        ready.record(stream)
                        stage_keep.append(dst_tab)
                        stage_job = _StageJob(
                            rows=np.ascontiguousarray(all_src[:num_dst_blocks]).astype(np.int64), dst_tab=dst_tab,
                            n_blocks=num_dst_blocks, plan=plan, B=self._stage_blocks, P=self._stage_P,
                            W=self._stage_W, J=self._stage_J, ready=ready, end_event=end_event, keep=stage_keep,
                            t_create=time.time(), cur_stream=int(cur_stream.cuda_stream))
                        pitched_path = "stage:srpt"
                    else:
                        n_half, n_dma = _staged_load(all_src, dst, op_idx, num_dst_blocks, plan, stream,
                                                     self._stage_stream, end_event, self._stage_buf,
                                                     self._stage_blocks, self._stage_P, self._stage_W,
                                                     self._stage_J, stage_keep)
                        pitched_path = "stage:%d:%d" % (n_half, n_dma)
                        self._sq.fence(end_event)   # its scatters hold both slots until its end event
                elif plan is not None and _PITCHED_BATCH:
                    _pitched_batch3d(src, dst, plan, num_dst_blocks, stream)
                    pitched_path = "pitched3d:%d" % num_dst_blocks
                elif plan is not None and _PITCHED:
                    _pitched_copies(src, dst, plan, num_dst_blocks, stream)
                    pitched_path = "pitched2d:%d" % num_dst_blocks
                else:
                    fn(
                        src,
                        dst,
                        sizes,
                        is_src_access_order_any=is_src_access_order_any,
                    )
                if _nvtx.ON:
                    torch.cuda.nvtx.range_pop()
            if not paced and not (lw_async and layer_groups) and not use_ipc and stage_keep is None:
                end_event.record(stream)   # a staged load recorded it on the scatter stream
        t_ret = time.time()
        self._ref_ends = None

        self._transfer_events[job_id] = end_event
        self._lock.acquire()
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                batch_src=batch_src,
                batch_dst=batch_dst,
                batch_sizes=batch_sizes,
                num_ops=op_idx,
                ops_raw=ops_raw,
                keep=stage_keep if stage_keep is not None else (strata_keep or None),
                pitched=qplan,
                pb_n=num_dst_blocks if qplan is not None else 0,
                next_op=0,
                submitted=not paced and not (lw_async and layer_groups) and stage_job is None,
                stage_job=stage_job,
                is_src_access_order_any=is_src_access_order_any,
                t_submit=t_call,
                t_ret=t_ret,
                bid=_nvtx.cur_bid(),
                layer_groups=layer_groups if lw_async and layer_groups else None,
                layer_events={} if lw_async and layer_groups else None,
                path=pitched_path or "sm" if route_sm else pitched_path or ("ipc" if use_ipc else ("autosm" if auto_sm else (
                    "autodma" if self._auto_on and mode == "queue" and op_idx > 0 else (
                        "%s:%s" % (mode, ":".join(map(str, val)))
                        if mode in ("tritonx", "tritongc") and op_idx > 0 and not layerwise else "")))),
            )
        )
        if lw_async:
            LW_JOBS[job_id] = self._transfers[-1]
            if not layer_groups:   # nothing to copy: report at once
                _io_flags.job_done(job_id)
            self._start_bg()
        try:
            if paced:
                self._pump()
            if stage_job is not None:
                stage_job.transfer = self._transfers[-1]
                self._sq.add(stage_job, self._stage_buf, self._stage_stream)
                self._sq_used = True
                self._start_bg()
                self._pump_stage()
        finally:
            self._lock.release()

        # success
        return True

    def _pump_stage(self, force: bool = False) -> None:
        """E2: submit queued staged SRPT halves (callers hold self._lock). A transfer turns submitted only after its
        job's last half and end event; with force every queued half is submitted now (ordered on the GPU by events)."""
        if self._sq.pending():
            self._sq.pump(self._stage_buf, self._stage_stream, force)
        for t in self._transfers:
            j = t.stage_job
            if j is not None and j.submitted and not t.submitted:
                t.path = "stage:%d:%d:s" % (j.n_halves, j.copies)
                t.pump_max_ms, t.pump_sum_ms = j.host_max_ms, j.host_sum_ms
                t.submitted = True

    def _start_bg(self) -> None:
        if self._bg is not None:
            return
        self._bg = threading.Thread(target=self._bg_loop, daemon=True, name="kv-xfer-bg")
        self._bg.start()

    def _bg_loop(self) -> None:
        if self._bg_device is not None:
            torch.cuda.set_device(self._bg_device)
        while True:
            try:
                if not self.gpu_to_cpu:
                    mode = self._mode()[0]
                    if mode == "queue" and self._q_bgonly:
                        self._pump_queue_bg()
                    elif mode == "queue" and self._q_thread:
                        with self._lock:
                            self._pump_queue()
                    if LAYERWISE_ASYNC:
                        with self._lock:
                            self._pump_layers()
                    if self._sq.pending():   # E2 staged SRPT halves, whatever the control says now
                        with self._lock:
                            self._pump_stage()
                early = not self.gpu_to_cpu and "e" in _io_flags.flags()
                if self._xfer_log is not None or early:
                    with self._lock:
                        snap = list(self._transfers)
                    now = time.time()
                    for t in snap:
                        if t.t_start_seen == 0.0 and t.start_event.query():
                            t.t_start_seen = now
                        if t.submitted and t.t_end_seen == 0.0 and t.end_event.query():
                            t.t_end_seen = now
                            if not self.gpu_to_cpu:
                                _io_flags.job_done(t.job_id)
            except Exception as e:  # never kill the engine from here
                logger.warning_once("kv-xfer-bg: %s", e)
            time.sleep(0.0005)

    def _pump_layers(self) -> None:
        """Baton-style layer-wise load: submit layers in order, <= LW_WINDOW in flight,
        publish one event per layer, report layer-0 readiness to the scheduler."""
        lw = [t for t in self._transfers if t.layer_groups is not None]
        if not lw:
            return
        for t in lw:
            if not t.first_ready and t.layer_events:
                ev0 = t.layer_events.get(t.layer_groups[0][0])
                if ev0 is not None and ev0.query():
                    t.first_ready = True
                    _io_flags.job_done(t.job_id)
        while self._lw_inflight and self._lw_inflight[0].query():
            self._lw_inflight.popleft()
        published = False
        while len(self._lw_inflight) < LW_WINDOW:
            t = next((x for x in lw if x.layer_next < len(x.layer_groups)), None)
            if t is None:
                break
            name, a, b = t.layer_groups[t.layer_next]
            with current_platform.stream(t.stream):
                if b > a:
                    self._swap_blocks_batch(
                        t.batch_src[a:b],
                        t.batch_dst[a:b],
                        t.batch_sizes[a:b],
                        is_src_access_order_any=t.is_src_access_order_any,
                    )
                ev = torch.Event()
                ev.record(t.stream)
                t.layer_next += 1
                if t.layer_next == len(t.layer_groups):
                    t.end_event.record(t.stream)
                    t.submitted = True
            with LW_COND:
                t.layer_events[name] = ev
            self._lw_inflight.append(ev)
            published = True
        if published:
            with LW_COND:
                LW_COND.notify_all()

    def _pacing_budget(self) -> int:
        mode, val = self._mode()
        if mode in ("pace", "pace_in"):
            return val
        if mode == "adapt":
            nbytes = (-val / 100.0) * self._pace_bw * self._pace_step_s
            return int(min(max(nbytes, 16 << 20), 1 << 30))
        return 0

    def _observe_step(self) -> None:
        now = time.perf_counter()
        if self._pace_last_call is not None:
            dt = now - self._pace_last_call
            dt = 0.05 if dt < 0.005 else min(dt, 1.0)
            self._pace_step_s = 0.5 * self._pace_step_s + 0.5 * dt
        self._pace_last_call = now

    def _mode(self) -> tuple[str, int]:
        """Control setting: '0' stock, '<n>' pace n bytes per chunk from
        get_finished(), 'in:<n>' also pump right before the forward (after the
        step's input copies), '-<p>' adaptive, 'triton<k>' Triton UVA copy with
        k programs for every page size (no pacing)."""
        if self._pace_file is not None:
            try:
                mtime = os.stat(self._pace_file).st_mtime
                if mtime != self._pace_file_mtime:
                    with open(self._pace_file) as f:
                        self._pace_raw = f.read().strip() or "0"
                    self._pace_file_mtime = mtime
            except OSError:
                pass
        raw = getattr(self, "_pace_raw", str(self._pace_bytes))
        raw, _, xs = raw.partition("@x")
        self._stage_gather = False   # 243: set by the ctrlstage "g" flag below
        # 243: "nostore" (stock loads, no SM control path) or the ctrlstage "z" flag: stores copy nothing and are
        # reported done at once (paired no-store control of the store experiment; the CPU tier then holds garbage
        # for those blocks, so a run that uses it must never restore them)
        self._store_skip = raw == "nostore"
        self._split = int(xs) if xs.isdigit() and int(xs) > 1 else 1
        self._auto_on = raw.startswith("ctrlauto")
        try:
            if self._auto_on:
                self._q_cap, self._q_chunk = 16384, 4096
                self._q_dma, self._q_route, self._q_thread, self._q_srpt = True, False, False, True
                self._q_bgonly = False
                self._q_pitched = self._q_order = False
                return "queue", self._q_cap
            if raw.startswith("ctrlq:"):
                parts = raw[6:].split(":")
                cap, chunk = int(parts[0]), int(parts[1])
                flags = parts[2] if len(parts) > 2 else ""
                self._q_cap, self._q_chunk = cap, chunk
                self._q_dma = "D" in flags
                self._q_route = "B" in flags
                if self._q_route and len(parts) >= 6:
                    self._q_route_pwj = tuple(int(x) for x in parts[3:6])
                self._q_bgonly = "b" in flags
                self._q_thread = "t" in flags or self._q_bgonly
                self._q_srpt = "s" in flags
                self._q_pitched = "p" in flags
                self._q_order = "o" in flags
                if (self._q_thread or "e" in flags) and not self.gpu_to_cpu:
                    self._start_bg()
                return "queue", cap
            if raw.startswith(("ctrlstage:", "stage:")):
                # "ctrlstage:<B>:<P>[:<W>:<J>][:<flags>]" staged load + SM control path (ctrl_uva sees the "ctrl"
                # prefix); "stage:..." the same without the SM control path. A non-numeric last field is flags:
                # "s" = shortest remaining restore first between staged restores (E2, _StageQueue)
                fields = raw.split(":")[1:]
                flags = fields.pop() if fields and not fields[-1].isdigit() else ""
                parts = [int(x) for x in fields]
                self._stage_srpt = "s" in flags
                self._stage_hp = "h" in flags
                self._stage_gather = "g" in flags
                self._store_skip = "z" in flags
                if self._stage_srpt and not self.gpu_to_cpu:
                    self._start_bg()
                self._stage_blocks = parts[0]
                self._stage_P = parts[1] if len(parts) > 1 else 16
                self._stage_W = parts[2] if len(parts) > 2 else 4
                self._stage_J = parts[3] if len(parts) > 3 else 4
                if not self.gpu_to_cpu and self._stage_warm != (self._stage_P, self._stage_W, self._stage_J):
                    _stage_warmup(self.dst_tensors[0].device, self._stage_P, self._stage_W, self._stage_J)
                    self._stage_warm = (self._stage_P, self._stage_W, self._stage_J)
                if (self.gpu_to_cpu and self._stage_gather
                        and self._gather_warm != (self._stage_P, self._stage_W, self._stage_J)):
                    _gather_warmup(self.src_tensors[0].device, self._stage_P, self._stage_W, self._stage_J)
                    self._gather_warm = (self._stage_P, self._stage_W, self._stage_J)
                return "stage", self._stage_blocks
            if raw.startswith("strata:"):
                # "strata:<blocks>[:<warps>]" bulk restore through Strata's kernel (133), SGLang default 2 x 32
                parts = [int(x) for x in raw.split(":")[1:]]
                self._strata_bq = parts[0]
                self._strata_nw = parts[1] if len(parts) > 1 else 32
                return "strata", self._strata_bq
            if raw == "dma":
                return "dma", 0
            if raw == "ipc":
                return "ipc", 0
            if raw == "ideal":
                # aris 209 ("GPU hit (ideal)" path): a CPU->GPU load copies nothing and is reported done at its end
                # event, as if the restored prefix had already been in GPU memory. Block allocation, prefix-cache
                # entries and stores (GPU->CPU) are unchanged; the restored blocks keep stale KV, so the outputs differ
                # (timing runs only, byte check off). Step-critical copies stay on vLLM's default path (no "ctrl").
                return "ideal", 0
            if raw.startswith("evq:"):
                self._evq_n = int(raw[4:])
                return "evq", self._evq_n
            if raw.startswith(("triton:", "tritongc:")):
                head, *pwj = raw.split(":")
                cache = 1 if pwj and pwj[-1] == "c" else 0   # "triton:P:W:J:c" = cache-bypass kernel (exp 129)
                pwj = pwj[:-1] if cache else pwj
                return ("tritonx" if head == "triton" else "tritongc"), tuple(int(x) for x in pwj) + (cache,)
            if raw.startswith("triton"):
                return "triton", int(raw[6:])
            if raw.startswith("in:"):
                return "pace_in", int(raw[3:])
            n = int(raw)
        except ValueError:
            return "stock", 0
        if n > 0:
            return "pace", n
        if n < 0:
            return "adapt", n
        return "stock", 0

    def _pacing_setting(self) -> int:
        mode, _ = self._mode()
        return 0 if mode in ("stock", "dma", "triton", "tritonx", "tritongc", "stage", "strata", "ideal") else 1

    def pump_at_inputs(self) -> None:
        """Called right before the forward, after the step's input copies."""
        if self.gpu_to_cpu:
            return
        mode = self._mode()[0]
        if mode == "pace_in":
            self._pump()
        elif mode == "evq":
            self._evq_last_hook = time.time()   # a forward follows: no fallback submission
            if any(not t.submitted for t in self._transfers):
                ready = torch.Event()
                ready.record(torch.cuda.current_stream())
                with self._lock:
                    self._pump_evq(ready)

    def _pump_evq(self, ready) -> None:
        """'evq:<n>' baseline: one chunk of n descriptors per engine step, submitted from
        the pre-forward hook and ordered on the GPU after that step's input copies (the
        load stream waits on an input-ready event); at most two chunks in flight (the
        host runs one step ahead). With no hook call for 50 ms (no forward), a chunk is
        submitted without the event so that the load still progresses."""
        now = time.time()
        if ready is None and now - self._evq_last_hook < 0.05:
            return
        if ready is not None:
            self._evq_last_hook = now
        while self._evq_inflight and self._evq_inflight[0].query():
            self._evq_inflight.popleft()
        if len(self._evq_inflight) >= 2:
            return
        pending = next((t for t in self._transfers if not t.submitted and t.stage_job is None), None)
        if pending is None:
            return
        if pending.pitched is not None:   # left over from a "p" queue control: finish it in blocks
            self._pump(force=True)
            return
        start = pending.next_op
        end = min(pending.num_ops, start + self._evq_n)
        with current_platform.stream(pending.stream):
            if ready is not None:
                pending.stream.wait_event(ready)
            if start == 0:
                prev = None
                for t in self._transfers:
                    if t is pending:
                        break
                    prev = t
                if prev is not None:
                    pending.stream.wait_event(prev.end_event)
            if _nvtx.ON:
                torch.cuda.nvtx.range_push(
                    f"kv_submit_chunk job={pending.job_id} ops={start}:{end} evq hook={int(ready is not None)}")
            ops.swap_blocks_batch(
                pending.batch_src[start:end],
                pending.batch_dst[start:end],
                pending.batch_sizes[start:end],
                is_src_access_order_any=pending.is_src_access_order_any,
            )
            if _nvtx.ON:
                torch.cuda.nvtx.range_pop()
            pending.next_op = end
            if ready is not None:
                pending.evq_hook += 1
            else:
                pending.evq_fallback += 1
            if end >= pending.num_ops:
                pending.end_event.record(pending.stream)
                pending.submitted = True
                ev = pending.end_event
            else:
                ev = torch.Event()
                ev.record(pending.stream)
        self._evq_inflight.append(ev)

    def _pump(self, force: bool = False) -> None:
        """Submit the next chunk of the oldest partially submitted load.

        Without force: only if the previous chunk has finished (one chunk in
        flight), and at most the pacing budget in bytes. With force: submit
        everything that is left (used by wait() and shutdown())."""
        mode = self._mode()[0]
        if not force and mode == "queue":
            if not self._q_bgonly:
                self._pump_queue()
            return
        if not force and mode == "evq":
            self._pump_evq(None)
            return
        pending = next(
            (t for t in self._transfers
             if not t.submitted and t.stage_job is None and (force or t.layer_groups is None)),
            None,
        )
        while pending is not None:
            if pending.pitched is not None:
                # a queue-mode pitched load (130): its progress is in blocks, not a descriptor prefix
                with current_platform.stream(pending.stream):
                    if pending.pb_next == 0:
                        prev = None
                        for t in self._transfers:
                            if t is pending:
                                break
                            prev = t
                        if prev is not None:
                            pending.stream.wait_event(prev.end_event)
                    _pitched_copies(pending.batch_src, pending.batch_dst, pending.pitched, pending.pb_n,
                                    pending.stream, pending.pb_next, pending.pb_n)
                    pending.pb_next, pending.next_op = pending.pb_n, pending.num_ops
                    pending.end_event.record(pending.stream)
                    pending.submitted = True
                    self._pace_last_event = pending.end_event
                pending = next((t for t in self._transfers if not t.submitted and t.stage_job is None), None)
                continue
            if pending.layer_groups is not None:
                # forced drain of a layer-wise load: submit what is left at once
                lg, k = pending.layer_groups, pending.layer_next
                pending.next_op = lg[k][1] if k < len(lg) else pending.num_ops
                pending.layer_next = len(lg)
            if not force and self._pace_last_event is not None:
                if not self._pace_last_event.query():
                    return
            budget = self._pacing_budget()
            sizes = pending.batch_sizes
            start = pending.next_op
            if force or self._pacing_setting() == 0:
                end = pending.num_ops
            else:
                csum = np.cumsum(sizes[start:pending.num_ops].numpy())
                end = start + max(1, int(np.searchsorted(csum, budget, side="right")))
            with current_platform.stream(pending.stream):
                if start == 0:
                    # keep FIFO order with the previous load (its end_event was
                    # not recorded when this transfer was created)
                    prev = None
                    for t in self._transfers:
                        if t is pending:
                            break
                        prev = t
                    if prev is not None:
                        pending.stream.wait_event(prev.end_event)
                self._swap_blocks_batch(
                    pending.batch_src[start:end],
                    pending.batch_dst[start:end],
                    sizes[start:end],
                    is_src_access_order_any=pending.is_src_access_order_any,
                )
                pending.next_op = end
                if end >= pending.num_ops:
                    pending.end_event.record(pending.stream)
                    pending.submitted = True
                    self._pace_last_event = pending.end_event
                else:
                    ev = torch.Event()
                    ev.record(pending.stream)
                    self._pace_last_event = ev
            if not force:
                return
            pending = next((t for t in self._transfers if not t.submitted and t.stage_job is None), None)

    def _pump_queue(self) -> None:
        while self._q_chunks and self._q_chunks[0][0].query():
            self._q_chunks.popleft()
        in_flight = sum(n for _, n in self._q_chunks)
        while True:
            if self._q_srpt:
                cands = [t for t in self._transfers if not t.submitted and t.stage_job is None]
                pending = min(cands, key=lambda t: t.num_ops - t.next_op) if cands else None
            else:
                pending = next((t for t in self._transfers if not t.submitted and t.stage_job is None), None)
            if pending is None:
                return
            plan = pending.pitched
            if plan is not None:
                b0 = pending.pb_next
                b1 = b0 + min(max(1, self._q_chunk // plan[0]), pending.pb_n - b0)
                start, n = pending.next_op, (b1 - b0) * plan[0]
            else:
                start = pending.next_op
                n = min(self._q_chunk, pending.num_ops - start)
            if in_flight + n > self._q_cap and in_flight > 0:
                return
            end = start + n
            t_pump = time.perf_counter()
            with current_platform.stream(pending.stream):
                if start == 0 and not self._q_srpt:
                    prev = None
                    for t in self._transfers:
                        if t is pending:
                            break
                        prev = t
                    if prev is not None:
                        pending.stream.wait_event(prev.end_event)
                if _nvtx.ON:
                    torch.cuda.nvtx.range_push(
                        f"kv_submit_chunk job={pending.job_id} ops={start}:{end} inflight={in_flight} queue")
                if plan is not None:
                    _pitched_copies(pending.batch_src, pending.batch_dst, plan, pending.pb_n, pending.stream, b0, b1)
                    pending.pb_next = b1
                else:
                    (ops.swap_blocks_batch if self._q_dma else self._swap_blocks_batch)(
                        pending.batch_src[start:end],
                        pending.batch_dst[start:end],
                        pending.batch_sizes[start:end],
                        is_src_access_order_any=pending.is_src_access_order_any,
                    )
                if _nvtx.ON:
                    torch.cuda.nvtx.range_pop()
                dt = (time.perf_counter() - t_pump) * 1e3
                pending.pump_max_ms = max(pending.pump_max_ms, dt)
                pending.pump_sum_ms += dt
                pending.next_op = end
                if end >= pending.num_ops:
                    pending.end_event.record(pending.stream)
                    pending.submitted = True
                    ev = pending.end_event
                else:
                    ev = torch.Event()
                    ev.record(pending.stream)
            self._q_chunks.append((ev, n))
            in_flight += n
            self._q_inflight_max = max(self._q_inflight_max, in_flight)

    def _pump_queue_bg(self) -> None:
        """'b' flag: the pump thread is the only submitter. self._lock is held
        only to pick a chunk (and order it after the previous load) and to
        record it, so an engine-thread get_finished() never waits for a
        cuMemcpyBatchAsync call."""
        while True:
            with self._lock:
                while self._q_chunks and self._q_chunks[0][0].query():
                    self._q_chunks.popleft()
                in_flight = sum(n for _, n in self._q_chunks)
                cands = [t for t in self._transfers if not t.submitted and t.stage_job is None]
                if not cands:
                    return
                pending = min(cands, key=lambda t: t.num_ops - t.next_op) if self._q_srpt else cands[0]
                if pending.pitched is not None:
                    self._pump_queue()
                    return
                start = pending.next_op
                n = min(self._q_chunk, pending.num_ops - start)
                if in_flight + n > self._q_cap and in_flight > 0:
                    return
                end = start + n
                if start == 0 and not self._q_srpt:
                    prev = None
                    for t in self._transfers:
                        if t is pending:
                            break
                        prev = t
                    if prev is not None:
                        pending.stream.wait_event(prev.end_event)
                pending.next_op = end
                last = end >= pending.num_ops
            ev = pending.end_event if last else torch.Event()
            t_pump = time.perf_counter()
            with current_platform.stream(pending.stream):
                if _nvtx.ON:
                    torch.cuda.nvtx.range_push(
                        f"kv_submit_chunk job={pending.job_id} ops={start}:{end} inflight={in_flight} queue")
                (ops.swap_blocks_batch if self._q_dma else self._swap_blocks_batch)(
                    pending.batch_src[start:end],
                    pending.batch_dst[start:end],
                    pending.batch_sizes[start:end],
                    is_src_access_order_any=pending.is_src_access_order_any,
                )
                if _nvtx.ON:
                    torch.cuda.nvtx.range_pop()
                ev.record(pending.stream)
            dt = (time.perf_counter() - t_pump) * 1e3
            with self._lock:
                pending.pump_max_ms = max(pending.pump_max_ms, dt)
                pending.pump_sum_ms += dt
                if last:
                    pending.submitted = True
                self._q_chunks.append((ev, n))
                self._q_inflight_max = max(self._q_inflight_max, in_flight + n)

    def _wait_bg_submitted(self, transfers: list) -> None:
        """'b' flag: the engine thread never submits; wait (without self._lock)
        until the pump thread has submitted these loads."""
        while any(not t.submitted for t in transfers):
            time.sleep(0.0002)

    def get_finished(self) -> list[TransferResult]:
        with self._lock:
            return self._get_finished_locked()

    def _get_finished_locked(self) -> list[TransferResult]:
        if not self.gpu_to_cpu:
            self._observe_step()
            self._pump()
            if self._sq.pending():   # E2: once per engine step as well as from the background thread
                self._pump_stage()
        if self._xfer_log is not None and not self.gpu_to_cpu:
            now = time.time()
            if self._xfer_last_call is not None and now - self._xfer_last_call > 0.1:
                self._xfer_log.write(
                    '{"ev":"gap","dir":"%s","t0":%.4f,"t1":%.4f,"inflight":%d,'
                    '"inflight_bytes":%d,"pid":%d}\n'
                    % (self._xfer_dir, self._xfer_last_call, now,
                       len(self._transfers),
                       sum(t.num_bytes for t in self._transfers), os.getpid())
                )
            self._xfer_last_call = now
        results: list[TransferResult] = []
        if self._gpu_log is not None:
            nxt = self._gpu_ref_next
            if nxt is not None and nxt[0].query() and not self._transfers:
                self._gpu_ref, self._gpu_ref_next = nxt, None
            elif nxt is None and not self._transfers and time.time() - self._gpu_ref[1] > 20.0:
                ev = torch.Event(enable_timing=True)
                t = time.time()
                ev.record(self._gpu_ref_stream)
                self._gpu_ref_next = (ev, t)
        if not self.gpu_to_cpu and (
            (self._mode()[0] == "queue" and self._q_srpt) or any(t.stage_job is not None for t in self._transfers)
        ):
            # out of order: SRPT finishes short loads first (a FIFO load still waits on the one before it on the GPU)
            done = [t for t in self._transfers if t.submitted and t.end_event.query()]
            if done:
                self._transfers = deque(
                    t for t in self._transfers if not any(t is d for d in done)
                )
        else:
            done = []
            while (
                self._transfers
                and self._transfers[0].submitted
                and self._transfers[0].end_event.query()
            ):
                done.append(self._transfers.popleft())
        for transfer in done:
            LW_JOBS.pop(transfer.job_id, None)
            if _nvtx.TRACE and not self.gpu_to_cpu:
                _nvtx.mark(f"restore_complete_report J={transfer.job_id} B={_nvtx.cur_bid()} issue_B={transfer.bid}")
            if self._verify_n and not self.gpu_to_cpu:
                self._verify_last = _verify_load(transfer, self._verify_n)
            elif self._verify_n and self.gpu_to_cpu and transfer.path != "nostore":
                self._verify_last = _verify_store(transfer, self._verify_n)   # 243: stock and gathered stores
            ipc_times = None
            if transfer.path == "ipc":
                # the loader process times the copy (the interprocess event has no timing)
                t_wait = time.time()
                while transfer.job_id not in self._ipc.times and time.time() - t_wait < 0.02:
                    time.sleep(0.0005)
                ipc_times = self._ipc.times.pop(transfer.job_id, (float("nan"), float("nan")))
                transfer_time = ipc_times[1] - ipc_times[0]
            else:
                transfer_time = (
                    transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
                )  # elapsed_time is in milliseconds
            result = TransferResult(
                job_id=transfer.job_id,
                success=True,
                transfer_size=transfer.num_bytes,
                transfer_time=transfer_time,
            )

            results.append(result)
            if self._gpu_log is not None:
                ref, t_ref = self._gpu_ref
                g_start, g_end = ipc_times if ipc_times is not None else (
                    t_ref + ref.elapsed_time(transfer.start_event) / 1e3,
                    t_ref + ref.elapsed_time(transfer.end_event) / 1e3)
                g_start, g_end = (x if x == x else -1.0 for x in (g_start, g_end))   # keep the line valid JSON
                self._gpu_log.write(
                    '{"dir":"%s","job":%d,"bytes":%d,"ops":%d,"mode":"%s","t_submit":%.6f,'
                    '"t_ret":%.6f,"g_start":%.6f,"g_end":%.6f,"t_detect":%.6f,"pid":%d,'
                    '"wait_unsubmitted":%d,"wait_drains":%d,"q_inflight_max":%d,'
                    '"verify_n":%d,"verify_bad":%d,"evq_hook":%d,"evq_fallback":%d,"ops_raw":%d,'
                    '"pump_max_ms":%.3f,"pump_sum_ms":%.3f,"stage_fallback":%d,"bid":%d,"bid_detect":%d}\n'
                    % (self._xfer_dir, transfer.job_id, transfer.num_bytes,
                       transfer.num_ops, transfer.path or self._mode()[0], transfer.t_submit,
                       transfer.t_ret, g_start, g_end, time.time(),
                       os.getpid(), self._wait_unsubmitted, self._wait_drains,
                       self._q_inflight_max, *self._verify_last, transfer.evq_hook, transfer.evq_fallback,
                       transfer.ops_raw or transfer.num_ops, transfer.pump_max_ms, transfer.pump_sum_ms,
                       self._sq_fallback, transfer.bid, _nvtx.cur_bid())
                )
            j = transfer.stage_job
            if self._sq_dbg is not None and j is not None:
                try:
                    g_ready_ms = transfer.start_event.elapsed_time(j.ready)
                except Exception:
                    g_ready_ms = -1.0
                self._sq_dbg.write(json.dumps(dict(
                    job=transfer.job_id, blocks=j.n_blocks, halves=j.n_halves, t_create=j.t_create,
                    t_ready_seen=j.t_ready_seen, t_first=j.t_first, t_detect=time.time(), cur_stream=j.cur_stream,
                    g_start_to_ready_ms=g_ready_ms, g_start_to_end_ms=transfer.start_event.elapsed_time(transfer.end_event)))
                    + "\n")
            if self._xfer_log is not None:
                self._xfer_log.write(
                    '{"ev":"xfer","dir":"%s","job":%d,"bytes":%d,"ops":%d,'
                    '"t_submit":%.4f,"t_detect":%.4f,"gpu_s":%.5f,'
                    '"t_start_seen":%.4f,"t_end_seen":%.4f,"pid":%d}\n'
                    % (self._xfer_dir, transfer.job_id, transfer.num_bytes,
                       transfer.num_ops, transfer.t_submit, time.time(),
                       transfer_time, transfer.t_start_seen, transfer.t_end_seen,
                       os.getpid())
                )
            self._stream_pool.append(transfer.stream)
            if transfer.path != "ipc":
                self._event_pool.append(transfer.end_event)
            self._event_pool.append(transfer.start_event)
            self._buffer_pool.append(
                (transfer.batch_src, transfer.batch_dst, transfer.batch_sizes)
            )
            del self._transfer_events[transfer.job_id]
        return results

    def wait(self, job_ids: set[int]):
        """Block until the given jobs finish. Only this handler's requested jobs
        are submitted; other pending loads keep their pacing and queue cap (a
        store flush used to force-submit every pending load)."""
        bg_wait: list = []
        with self._lock:
            if any(not t.submitted for t in self._transfers):
                self._wait_unsubmitted += 1
            needed = [t for t in self._transfers if not t.submitted and t.job_id in job_ids]
            if needed:
                self._wait_drains += 1
                if any(t.stage_job is not None for t in needed):
                    self._pump_stage(force=True)   # E2: the end events are recorded only by the last half
                needed = [t for t in needed if not t.submitted]
                if needed and self._mode()[0] == "queue" and self._q_bgonly:
                    bg_wait = needed
                elif needed and self._mode()[0] == "queue":
                    self._drain_queue_bounded(needed)
                elif needed:
                    self._pump(force=True)
        self._wait_bg_submitted(bg_wait)
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()

    def _drain_queue_bounded(self, needed: list) -> None:
        """Submit queue-mode loads until every transfer in `needed` is submitted,
        never exceeding the queue cap: when the cap is full, wait for the oldest
        in-flight chunk."""
        while any(not t.submitted for t in needed):
            before = sum(t.next_op for t in self._transfers)
            self._pump_queue()
            if sum(t.next_op for t in self._transfers) == before and self._q_chunks:
                self._q_chunks[0][0].synchronize()

    def shutdown(self) -> None:
        """Drain this direction and release its transfer-side resources."""
        if self._ipc is not None:
            self._ipc.close()
        if self._q_bgonly and self._bg is not None:
            with self._lock:
                unsubmitted = [t for t in self._transfers if not t.submitted]
            self._wait_bg_submitted(unsubmitted)
        with self._lock:
            if self._sq.pending():
                self._pump_stage(force=True)
            if any(not t.submitted for t in self._transfers):
                self._pump(force=True)
        sync_error: Exception | None = None
        while self._transfers:
            transfer = self._transfers[0]
            try:
                transfer.end_event.synchronize()
            except Exception as e:
                logger.exception(
                    "Failed to synchronize transfer end event; "
                    "skipping %d remaining transfers",
                    len(self._transfers) - 1,
                )
                self._transfers.clear()
                sync_error = e
                break
            self._transfers.popleft()

        self._transfer_events.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._buffer_pool.clear()
        self.src_tensors.clear()
        self.dst_tensors.clear()
        if sync_error is not None:
            raise sync_error


class CPUOffloadingWorker(OffloadingWorker):
    """OffloadingWorker for CPU offloading.

    Composes two SingleDirectionOffloadingHandler instances (one for each
    direction) and exposes them through the explicit submit_store /
    submit_load API.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_chunks: int,
        mmap_region: SharedOffloadRegion | None = None,
        canonical_layout: bool = False,
    ):
        assert not canonical_layout or mmap_region is not None
        # The caller owns mmap_region until this constructor returns. After a
        # successful construction, the worker is the sole owner and releases
        # it after both transfer directions have stopped.
        self._mmap_region = mmap_region
        pin_memory = PIN_MEMORY
        logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))
        if mmap_region is not None and pin_memory:
            pin_mmap_region(mmap_region)
        global _IPC_REGION
        _IPC_REGION = mmap_region

        canonical_bytes_per_block = (
            _canonical_block_sizes(kv_caches.group_data_refs, len(kv_caches.tensors))
            if canonical_layout
            else None
        )

        gpu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[torch.Tensor] = []
        for t_idx, kv_cache_tensor in enumerate(kv_caches.tensors):
            gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
            gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                (-1, gpu_page_size_bytes)
            )
            cpu_page_size_bytes = gpu_page_size_bytes * blocks_per_chunk

            if canonical_bytes_per_block is not None:
                assert mmap_region is not None
                cpu_tensor = mmap_region.create_next_canonical_view(
                    canonical_bytes_per_block[t_idx] * blocks_per_chunk
                )
            elif mmap_region is not None:
                cpu_tensor = mmap_region.create_next_worker_view(cpu_page_size_bytes)
            else:
                t0 = time.monotonic()
                cpu_tensor = torch.zeros(
                    (num_cpu_chunks, cpu_page_size_bytes),
                    dtype=torch.int8,
                    device="cpu",
                    pin_memory=pin_memory,
                )
                logger.debug(
                    "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",
                    num_cpu_chunks,
                    cpu_page_size_bytes,
                    num_cpu_chunks * cpu_page_size_bytes / 1e9,
                    time.monotonic() - t0,
                )

            gpu_tensors.append(gpu_tensor)
            cpu_tensors.append(cpu_tensor)

        self._store_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            gpu_to_cpu=True,
            canonical_layout=canonical_layout,
        )

        self._load_handler = SingleDirectionOffloadingHandler(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            blocks_per_chunk=blocks_per_chunk,
            layer_refs_per_group=kv_caches.group_data_refs,
            gpu_to_cpu=False,
            canonical_layout=canonical_layout,
        )

    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        """Async GPU -> CPU."""
        return self._store_handler.transfer_async(job_id, src_spec, dst_spec)

    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        """Async CPU -> GPU."""
        return self._load_handler.transfer_async(job_id, src_spec, dst_spec)

    def submit_load_layerwise_async(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        """Baton-style CPU -> GPU, layers submitted by the background thread."""
        return self._load_handler.transfer_async(
            job_id, src_spec, dst_spec, layerwise="async"
        )

    def submit_load_layerwise(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        """In-step CPU -> GPU, one batch and one event per layer (LAYER_EVENTS)."""
        return self._load_handler.transfer_async(
            job_id, src_spec, dst_spec, layerwise=True
        )

    def get_finished(self) -> list[TransferResult]:
        return self._store_handler.get_finished() + self._load_handler.get_finished()

    def pump_at_inputs(self) -> None:
        self._load_handler.pump_at_inputs()

    def wait(self, job_ids: set[int]) -> None:
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)

    def shutdown(self) -> None:
        handler_failed = False
        try:
            self._store_handler.shutdown()
        except Exception:
            logger.exception("Failed to shut down store offloading handler")
            handler_failed = True

        try:
            self._load_handler.shutdown()
        except Exception:
            logger.exception("Failed to shut down load offloading handler")
            handler_failed = True

        if self._mmap_region is not None:
            if handler_failed:
                try:
                    torch.accelerator.synchronize()
                except Exception:
                    logger.warning(
                        "Device sync before mmap cleanup failed; "
                        "proceeding with cleanup anyway",
                        exc_info=True,
                    )
            self._mmap_region.cleanup()
            self._mmap_region = None
