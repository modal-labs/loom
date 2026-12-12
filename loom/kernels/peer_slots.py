"""Map a BF16 slot buffer from every fabric peer into one GEMM destination."""

import ctypes
from math import gcd

import torch
import torch.distributed as dist


def _checked(operation, result):
    if int(result[0]):
        raise RuntimeError(f"{operation} failed with {result[0]}")
    return result[1] if len(result) > 1 else None


def _export(handle, handle_type, drv):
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


class PeerSlots:
    """Own one physical BF16 slot buffer per rank on a shared CUDA IMEX channel.

    `tensor[peer * stride + slot]` aliases `owner[slot]` on that peer. Each
    process maps the same allocations in group-rank order at a local contiguous
    virtual address. NCCL exchanges only the fabric handles during setup.
    All ranks must call close after their final use, before destroying the group.
    """

    def __init__(self, group, device, slots, width):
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
        prop.requestedHandleTypes = fabric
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
        try:
            # Keep every member in the setup collectives even if a single rank
            # lacks fabric support or runs out of memory. Handle bytes stay in-group.
            err = None
            try:
                local = _checked(
                    "cuMemCreate(FABRIC)", drv.cuMemCreate(self.span, prop, 0)
                )
                self.handles.append(local)
                raw = _export(local, fabric, drv)
            except RuntimeError as exc:
                err = exc
            self._check_group(err)
            send = torch.tensor(list(raw), device=self.device, dtype=torch.uint8)
            recv = send.new_empty(world * send.numel())
            dist.all_gather_into_tensor(recv, send, group=group)
            try:
                self.address = int(
                    _checked(
                        "cuMemAddressReserve",
                        drv.cuMemAddressReserve(self.size, 0, 0, 0),
                    )
                )
                for peer, data in enumerate(recv.cpu().view(world, -1).tolist()):
                    handle = local
                    if peer != rank:
                        shared = drv.CUmemFabricHandle()
                        shared.data = bytes(data)
                        handle = _checked(
                            f"cuMemImportFromShareableHandle(peer={peer})",
                            drv.cuMemImportFromShareableHandle(shared.getPtr(), fabric),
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
            except RuntimeError as exc:
                err = exc
            self._check_group(err)
        except BaseException:
            self._unmap()
            raise

    def _check_group(self, error):
        failed = torch.tensor(int(error is not None), device=self.device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
        if failed.item():
            if error is not None:
                raise error
            raise RuntimeError(
                "a peer failed to create or map its CUDA FABRIC slot allocation"
            )

    def _unmap(self):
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

    def close(self):
        if self.address:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._unmap()
