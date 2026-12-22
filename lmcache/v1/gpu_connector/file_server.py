# SPDX-License-Identifier: Apache-2.0
"""Prototype file server: reads files into registered memory for RDMA readers.

Each TCP connection owns one buffer. A request names a piece of a file; the
server reads it with O_DIRECT into the buffer and answers with the byte count,
and the client then reads the buffer over RDMA. The next request on the
connection says the client is done with the buffer.

Usage: python file_server.py <folder> <host> <port> [buffers] [ready file]
"""

# Standard
import base64
import json
import mmap
import os
import queue
import socketserver
import sys
import threading

PIECE_BYTES = 8 * 1024 * 1024


class Server(socketserver.ThreadingTCPServer):
    """Owns the buffers and the NIXL agent."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, folder: str, address: tuple[str, int], buffers: int) -> None:
        # Third Party
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t
        import numpy as np

        self.folder = folder
        self.memory = mmap.mmap(-1, buffers * PIECE_BYTES)
        self.base = np.frombuffer(self.memory, dtype=np.uint8).ctypes.data
        self.agent = nixl_agent(
            f"file-server-{os.getpid()}",
            nixl_agent_config(
                backends=["UCX"], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT
            ),
        )
        size = buffers * PIECE_BYTES
        self.agent.register_memory(
            self.agent.get_reg_descs([(self.base, size, 0, "")], "DRAM")
        )
        self.metadata = base64.b64encode(self.agent.get_agent_metadata()).decode()
        self.free: queue.Queue[int] = queue.Queue()
        for index in range(buffers):
            self.free.put(index * PIECE_BYTES)
        self.lock = threading.Lock()
        self.bytes_served = 0
        super().__init__(address, Handler)


class Handler(socketserver.StreamRequestHandler):
    """Serves one connection's requests in order."""

    disable_nagle_algorithm = True

    def handle(self) -> None:
        """Answer read requests until the client leaves."""
        server = self.server
        assert isinstance(server, Server)
        offset = server.free.get()
        view = memoryview(server.memory)[offset : offset + PIECE_BYTES]
        name, fd = "", -1
        try:
            hello = {"meta": server.metadata, "address": server.base + offset}
            self._send({**hello, "piece": PIECE_BYTES})
            for line in self.rfile:
                request = json.loads(line)
                try:
                    if request["name"] != name:
                        if fd >= 0:
                            os.close(fd)
                        name, fd = "", -1
                        if os.path.basename(request["name"]) != request["name"]:
                            raise PermissionError("not a plain file name")
                        path = os.path.join(server.folder, request["name"])
                        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                        name = request["name"]
                    done = 0
                    while done < request["size"]:
                        n = os.preadv(
                            fd, [view[done : request["size"]]], request["pos"] + done
                        )
                        if n == 0:
                            break
                        done += n
                    with server.lock:
                        server.bytes_served += done
                    self._send({"bytes": done})
                except (OSError, ValueError) as error:
                    self._send({"error": str(error)})
        except ConnectionError:
            pass
        finally:
            if fd >= 0:
                os.close(fd)
            server.free.put(offset)

    def _send(self, reply: dict) -> None:
        self.wfile.write(json.dumps(reply).encode() + b"\n")


def main() -> None:
    """Serve a folder until killed."""
    folder, host, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
    buffers = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    server = Server(folder, (host, port), buffers)
    if len(sys.argv) > 5:
        with open(sys.argv[5], "w") as ready:
            ready.write(str(server.server_address[1]))
    print("ready", server.server_address, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
