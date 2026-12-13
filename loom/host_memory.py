"""One CUDA-mapped copy of a frozen CPU tensor per host."""

from __future__ import annotations

import ctypes
import mmap
import os
import weakref
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor


def _mapping(size: int) -> tuple[mmap.mmap, bool]:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return mmap.mmap(-1, size), True

    # Each rank offers an empty memfd. Open the first one in our PID namespace
    # before closing the descriptors. No named files or /dev/shm quota needed.
    # Some Python builds lack os.memfd_create even on modern Linux.
    fd = ctypes.CDLL(None, use_errno=True).memfd_create(b"loom-host", 1)  # MFD_CLOEXEC
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    with os.fdopen(fd, "w+b") as offered:
        offered.truncate(size)
        host = (
            Path("/proc/sys/kernel/random/boot_id").read_text(),
            os.readlink("/proc/self/ns/pid"),
        )
        path = f"/proc/{os.getpid()}/fd/{fd}"
        peers = [(host, path)] * dist.get_world_size()
        dist.all_gather_object(peers, (host, path))
        leader = next(p for h, p in peers if h == host)
        with open(leader, "r+b") as shared:
            mapping = mmap.mmap(shared.fileno(), size, flags=mmap.MAP_SHARED)
        dist.barrier()
    return mapping, leader == path


def _unregister(mapping: mmap.mmap, ptr: int, device: int) -> None:
    # Keep the mapping alive until all outstanding asynchronous reads finish.
    with torch.cuda.device(device):
        torch.cuda.synchronize()
        torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(ptr))


def host_writer(weight: Tensor) -> bool:
    """Only one rank per mapping may stream or restore a checkpoint into it."""
    return getattr(weight.untyped_storage(), "_loom_host_writer", True)


def shared_pinned_like(weight: Tensor, device: torch.device) -> Tensor:
    """Allocate collectively. The writer must finish before peer ranks read."""
    mapping, writer = _mapping(weight.nbytes)
    data = torch.frombuffer(mapping, dtype=weight.dtype).view(weight.shape)
    storage = data.untyped_storage()
    setattr(storage, "_loom_host_writer", writer)
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        ptr = data.data_ptr()
        torch.cuda.check_error(
            torch.cuda.cudart().cudaHostRegister(ptr, data.nbytes, 2)
        )
    # Tie the registration to all tensor views, including detached state dicts.
    cleanup = weakref.finalize(storage, _unregister, mapping, ptr, index)
    cleanup.atexit = False
    return data
