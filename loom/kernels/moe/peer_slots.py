"""Map a BF16 slot buffer from every fabric peer into one GEMM destination."""

from __future__ import annotations

import ctypes
import os
import socket
import time
from array import array
from contextlib import ExitStack
from math import gcd
from types import ModuleType
from typing import TYPE_CHECKING, SupportsInt, TypeVar, overload

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from cuda.bindings.driver import (
        CUmemAllocationHandleType,
        CUmemGenericAllocationHandle,
    )

_Result = TypeVar("_Result")
_FD_TIMEOUT = 15


@overload
def _checked(operation: str, result: tuple[SupportsInt]) -> None: ...


@overload
def _checked(operation: str, result: tuple[SupportsInt, _Result]) -> _Result: ...


def _checked(
    operation: str, result: tuple[SupportsInt] | tuple[SupportsInt, _Result]
) -> _Result | None:
    if int(result[0]):
        raise RuntimeError(f"{operation} failed with {result[0]}")
    return result[1] if len(result) > 1 else None


def _export(
    handle: CUmemGenericAllocationHandle,
    handle_type: CUmemAllocationHandleType,
    drv: ModuleType,
) -> bytes:
    # cuda-python 13.x exports POSIX handles as integers. The FABRIC ABI writes
    # an opaque 64-byte struct to the caller's buffer, so pass that buffer itself.
    out = drv.CUmemFabricHandle()
    export = ctypes.CDLL("libcuda.so.1").cuMemExportToShareableHandle
    status = export(
        ctypes.c_void_p(out.getPtr()),
        ctypes.c_uint64(int(handle)),
        ctypes.c_int(int(handle_type)),
        ctypes.c_ulonglong(0),
    )
    _checked("cuMemExportToShareableHandle(FABRIC)", (status,))
    return out.data


def _exchange_fds(
    sock: socket.socket, fd: int, addresses: list[bytes], rank: int, stack: ExitStack
) -> list[int]:
    """Send the allocation itself over a Unix socket. FD numbers are process-local."""
    handles = [-1] * len(addresses)
    handles[rank] = fd
    rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", [fd]))]
    for step in range(1, len(addresses)):
        peer = (rank + step) % len(addresses)
        # Python's timed send polls first. gVisor never reports POLLOUT for
        # unconnected Unix datagrams, even when sendmsg can deliver the FD.
        sock.setblocking(False)
        deadline = time.monotonic() + _FD_TIMEOUT
        while True:
            try:
                sock.sendmsg([b"x"], rights, 0, addresses[peer])
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"sending CUDA FD to peer {peer}") from exc
                time.sleep(0.001)
        sock.settimeout(_FD_TIMEOUT)
        _, received, _, sender = socket.recv_fds(sock, 1, 1)
        for item in received:
            stack.callback(os.close, item)
        if (
            len(received) != 1
            or sender not in addresses
            or handles[addresses.index(sender)] != -1
        ):
            raise RuntimeError("invalid peer allocation descriptor")
        handles[addresses.index(sender)] = received[0]
    return handles


class PeerSlots:
    """Own one physical BF16 slot buffer per NVLink peer.

    `tensor[peer * stride + slot]` aliases `owner[slot]` on that peer. Each
    process maps the same allocations in group-rank order at a local contiguous
    virtual address. NCCL exchanges fabric handles or local Unix socket
    addresses during setup. Local-only hosts exchange allocation FDs directly.
    All ranks must call close after their final use, before destroying the group.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device | str | int,
        slots: int,
        width: int,
    ) -> None:
        from cuda.bindings import driver as drv

        if group is None or min(slots, width) < 1:
            raise ValueError(
                "expected an initialized group and positive slot dimensions"
            )
        self.group = group
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if self.device.type != "cuda":
            raise ValueError("peer slots require a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        prop = drv.CUmemAllocationProp()
        prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = self.device.index
        fabric = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        supports_fabric = _checked(
            "cuDeviceGetAttribute(FABRIC)",
            drv.cuDeviceGetAttribute(
                drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                self.device.index,
            ),
        )
        kind = (
            fabric
            if supports_fabric
            else drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        prop.requestedHandleTypes = kind
        granularity = _checked(
            "cuMemGetAllocationGranularity(FABRIC)",
            drv.cuMemGetAllocationGranularity(
                prop,
                drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ),
        )
        unit = granularity // gcd(granularity, width * 2)
        self.stride = ((slots + unit - 1) // unit) * unit
        self.span = self.stride * width * 2
        world = dist.get_world_size(group)
        if self.stride * world > 2**31 - 1:
            raise ValueError("peer slots exceed the signed int32 scatter-index range")
        self.size = world * self.span
        self.address = 0
        self.handles = []
        self._mapped = 0
        self.tensor = self.owner = None
        rank = dist.get_rank(group)
        stack = ExitStack()
        try:
            # Keep every member in the setup collectives even if a single rank
            # lacks fabric support or runs out of memory. Handle bytes stay in-group.
            err = None
            try:
                local = _checked(
                    f"cuMemCreate({kind})", drv.cuMemCreate(self.span, prop, 0)
                )
                self.handles.append(local)
                if supports_fabric:
                    raw = _export(local, fabric, drv)
                else:
                    fd = _checked(
                        "export CUDA FD",
                        drv.cuMemExportToShareableHandle(local, kind, 0),
                    )
                    stack.callback(os.close, fd)
                    sock = stack.enter_context(
                        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                    )
                    raw = b"\x00loom-" + os.urandom(16)
                    sock.bind(raw)
            except (RuntimeError, OSError) as exc:
                err = exc
            self._check_group(err)
            send = torch.tensor(list(raw), device=self.device, dtype=torch.uint8)
            recv = send.new_empty(world * send.numel())
            dist.all_gather_single(recv, send, group=group)
            try:
                self.address = int(
                    _checked(
                        "cuMemAddressReserve",
                        drv.cuMemAddressReserve(self.size, 0, 0, 0),
                    )
                )
                names = [bytes(row) for row in recv.cpu().view(world, -1).tolist()]
                if not supports_fabric:
                    fds = _exchange_fds(sock, fd, names, rank, stack)
                for peer, data in enumerate(names):
                    handle = local
                    if peer != rank:
                        if supports_fabric:
                            shared = drv.CUmemFabricHandle()
                            shared.data = data
                            token = shared.getPtr()
                        else:
                            token = fds[peer]
                        handle = _checked(
                            f"cuMemImportFromShareableHandle(peer={peer})",
                            drv.cuMemImportFromShareableHandle(token, kind),
                        )
                        self.handles.append(handle)
                    _checked(
                        f"cuMemMap(peer={peer})",
                        drv.cuMemMap(
                            self.address + peer * self.span, self.span, 0, handle, 0
                        ),
                    )
                    self._mapped += 1
                access = drv.CUmemAccessDesc()
                access.location = prop.location
                access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                _checked(
                    "cuMemSetAccess",
                    drv.cuMemSetAccess(self.address, self.size, [access], 1),
                )
                storage = torch._C._construct_storage_from_data_pointer(
                    self.address, self.device, self.size
                )
                self.tensor = torch.empty(
                    0, device=self.device, dtype=torch.bfloat16
                ).set_(storage, 0, (world * self.stride, width), (width, 1))
                self.owner = self.tensor.narrow(0, rank * self.stride, self.stride)
            except (RuntimeError, OSError) as exc:
                err = exc
            self._check_group(err)
        except BaseException:
            self._unmap()
            raise
        finally:
            stack.close()

    def buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the peer table and local rows for a live mapping."""
        if self.tensor is None or self.owner is None:
            raise RuntimeError("the peer slot mapping has been closed")
        return self.tensor, self.owner

    def _check_group(self, error: RuntimeError | OSError | None) -> None:
        failed = torch.tensor(int(error is not None), device=self.device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
        if failed.item():
            if error is not None:
                raise error
            raise RuntimeError(
                "a peer failed to create or map its CUDA peer allocation"
            )

    def _unmap(self) -> None:
        from cuda.bindings import driver as drv

        self.owner = self.tensor = None
        for peer in reversed(range(self._mapped)):
            _checked(
                "cuMemUnmap", drv.cuMemUnmap(self.address + peer * self.span, self.span)
            )
        self._mapped = 0
        for handle in self.handles:
            _checked("cuMemRelease", drv.cuMemRelease(handle))
        self.handles.clear()
        if self.address:
            _checked("cuMemAddressFree", drv.cuMemAddressFree(self.address, self.size))
            self.address = 0

    def close(self) -> None:
        if self.address:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._unmap()
