# SPDX-License-Identifier: Apache-2.0
"""Prototype reader: files of file_server.py read over RDMA into GPU memory.

Same methods as CuFileReader, so FILE_DMA does not know which one it uses.
"""

# Standard
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import base64
import json
import os
import socket
import threading
import time

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.file_reader import ALIGN_BYTES, FileTarget, PiecesRead
from lmcache.v1.memory_management import PendingRead

logger = init_logger(__name__)


class RemoteFileReader:
    """Reads files from one server on its own threads."""

    align_bytes = ALIGN_BYTES

    def __init__(
        self,
        host: str,
        port: int,
        threads: int = 32,
        timeout_s: float = 10.0,
        through_host: bool = False,
    ) -> None:
        """
        Args:
            host: The file server's address.
            port: Its port.
            threads: Reads in flight; each has its own connection.
            timeout_s: How long the server may take to answer a request.
            through_host: Read into host memory and copy to the GPU, to
                measure what reading straight into the GPU saves.
        """
        # Third Party
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

        self._address = (host, port)
        self._timeout_s = timeout_s
        self._through_host = through_host
        self._agent = nixl_agent(
            f"file-reader-{os.getpid()}-{id(self)}",
            nixl_agent_config(
                backends=["UCX"], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT
            ),
        )
        self._regions: dict[int, tuple[torch.Tensor, torch.Tensor, object]] = {}
        self._next_region = 1
        self._peers: dict[str, str] = {}
        self._lock = threading.Lock()
        self._local = threading.local()
        self._pool = ThreadPoolExecutor(threads, "lmcache-remote-file")

    def has_region(self, region_id: int) -> bool:
        """Return whether region_id is a region of this reader."""
        return region_id in self._regions

    def register_region(self, buffer: torch.Tensor) -> int:
        """Register a flat uint8 GPU buffer that starts on a page."""
        if buffer.data_ptr() % ALIGN_BYTES or buffer.numel() % ALIGN_BYTES:
            raise ValueError("A region needs whole aligned pages")
        landing = buffer
        if self._through_host:
            landing = torch.empty(buffer.numel(), dtype=torch.uint8, pin_memory=True)
        kind, device = self._memory(landing)
        descs = self._agent.get_reg_descs(
            [(landing.data_ptr(), landing.numel(), device, "")], kind
        )
        self._agent.register_memory(descs)
        with self._lock:
            region_id = self._next_region
            self._next_region += 1
            self._regions[region_id] = (buffer, landing, descs)
        logger.info(
            "Remote file region %d: %d MiB of %s",
            region_id,
            buffer.numel() >> 20,
            landing.device,
        )
        return region_id

    def deregister_region(self, region_id: int) -> None:
        """Release a region; no read into it may be running."""
        self._agent.deregister_memory(self._regions.pop(region_id)[2])

    def read_many(self, region_id: int, targets: Sequence[FileTarget]) -> PendingRead:
        """Start reading files into a region, as CuFileReader.read_many."""
        buffer, landing, _ = self._regions[region_id]
        futures: list[Future[None]] = []
        for target in targets:
            if target.offset % ALIGN_BYTES:
                raise ValueError("A read starts on a page")
            name = os.path.basename(target.path)
            for pos in range(0, target.size, self._piece_bytes()):
                size = min(target.size - pos, self._piece_bytes())
                futures.append(
                    self._pool.submit(
                        self._read,
                        buffer,
                        landing,
                        name,
                        pos,
                        size,
                        target.offset + pos,
                    )
                )
        return PiecesRead(futures)

    @staticmethod
    def _piece_bytes() -> int:
        return 8 * 1024 * 1024

    @staticmethod
    def _memory(tensor: torch.Tensor) -> tuple[str, int]:
        if tensor.device.type == "cuda":
            return "VRAM", tensor.device.index
        return "DRAM", 0

    def _connection(self) -> tuple[socket.socket, object, str, int]:
        """This thread's connection: socket, reader, peer name, its buffer."""
        connection = getattr(self._local, "connection", None)
        if connection is None:
            sock = socket.create_connection(self._address, self._timeout_s)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            lines = sock.makefile("rb")
            hello = json.loads(lines.readline() or b"null")
            if hello is None:
                raise ConnectionError("The file server closed the connection")
            with self._lock:
                peer = self._peers.get(hello["meta"])
                if peer is None:
                    peer = self._agent.add_remote_agent(base64.b64decode(hello["meta"]))
                    if isinstance(peer, bytes):
                        peer = peer.decode()
                    self._peers[hello["meta"]] = peer
            connection = (sock, lines, peer, hello["address"])
            self._local.connection = connection
        return connection

    def _read(
        self,
        buffer: torch.Tensor,
        landing: torch.Tensor,
        name: str,
        pos: int,
        size: int,
        offset: int,
    ) -> None:
        try:
            sock, lines, peer, address = self._connection()
            padded = -(-size // ALIGN_BYTES) * ALIGN_BYTES
            request = {"name": name, "pos": pos, "size": padded}
            sock.sendall(json.dumps(request).encode() + b"\n")
            reply = json.loads(lines.readline() or b"null")  # type: ignore[attr-defined]
            if reply is None:
                raise ConnectionError("The file server closed the connection")
        except Exception:
            # The stream may be out of step: the next read reconnects.
            connection = getattr(self._local, "connection", None)
            if connection is not None:
                connection[0].close()
                self._local.connection = None
            logger.exception("Remote read of %s failed", name)
            raise
        if reply.get("bytes", -1) < size:
            logger.error("Remote read of %s at %d: %s", name, pos, reply)
            raise OSError(f"Remote read of {name} at {pos}: {reply}")
        self._rdma_read(landing, offset, size, peer, address)
        if landing is not buffer:
            stream = getattr(self._local, "stream", None)
            if stream is None:
                stream = self._local.stream = torch.cuda.Stream(buffer.device)
            with torch.cuda.stream(stream):
                buffer[offset : offset + size].copy_(
                    landing[offset : offset + size], non_blocking=True
                )
            stream.synchronize()

    def _rdma_read(
        self, landing: torch.Tensor, offset: int, size: int, peer: str, address: int
    ) -> None:
        """Read the server's buffer; returns only once the read stopped."""
        agent = self._agent
        kind, device = self._memory(landing)
        local = agent.get_xfer_descs(
            [(landing.data_ptr() + offset, size, device)], kind
        )
        remote = agent.get_xfer_descs([(address, size, 0)], "DRAM")
        handle = agent.initialize_xfer("READ", local, remote, peer)
        try:
            state = agent.transfer(handle)
            while state == "PROC":
                time.sleep(2e-5)
                state = agent.check_xfer_state(handle)
        finally:
            agent.release_xfer_handle(handle)
        if state != "DONE":
            logger.error("RDMA read ended as %s", state)
            raise OSError(f"RDMA read ended as {state}")
