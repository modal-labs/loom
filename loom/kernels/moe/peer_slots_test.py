from __future__ import annotations

import os
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Any

import pytest

from .peer_slots import _exchange_fds


def test_peer_fd_exchange(monkeypatch: pytest.MonkeyPatch) -> None:
    sendmsg = socket.socket.sendmsg

    def exchange(rank: int) -> list[int]:
        with ExitStack() as stack:
            sock = peers[rank]
            handles = _exchange_fds(sock, sock.fileno(), addresses, rank, stack)
            return [os.fstat(fd).st_ino for fd in handles]

    def send(sock: socket.socket, *args: Any) -> int:
        # A timed send would stall before the syscall on gVisor.
        assert sock.gettimeout() == 0
        if sock in busy:
            busy.remove(sock)
            raise BlockingIOError
        return sendmsg(sock, *args)

    with ExitStack() as stack:
        peers = [
            stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
            for _ in range(3)
        ]
        addresses = [b"\x00" + os.urandom(16) for _ in peers]
        for sock, address in zip(peers, addresses, strict=True):
            sock.bind(address)
        busy = set(peers)
        monkeypatch.setattr(socket.socket, "sendmsg", send)
        expected = [os.fstat(sock.fileno()).st_ino for sock in peers]
        with ThreadPoolExecutor(max_workers=len(peers)) as pool:
            for handles in pool.map(exchange, range(len(peers))):
                assert handles == expected
