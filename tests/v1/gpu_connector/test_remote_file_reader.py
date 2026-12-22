# SPDX-License-Identifier: Apache-2.0
"""RemoteFileReader: a file server's files, over RDMA, into GPU memory.

Needs a GPU, NIXL and a direct-I/O folder in LMCACHE_GDS_TEST_DIR.
"""

# Standard
import os
import signal
import subprocess
import sys
import time

# Third Party
import pytest
import torch

pytest.importorskip("nixl")

# First Party
from lmcache.v1.gpu_connector import file_server
from lmcache.v1.gpu_connector.file_reader import FileTarget
from lmcache.v1.gpu_connector.remote_file_reader import RemoteFileReader

PAGE = 4096
MIB = 1 << 20

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "LMCACHE_GDS_TEST_DIR" not in os.environ,
    reason="needs a GPU and LMCACHE_GDS_TEST_DIR",
)


class Setup:
    """A server process over a folder of files, and a registered GPU buffer."""

    def __init__(self, folder, through_host=False, timeout_s=3.0):
        self.folder = folder
        ready = folder / "ready"
        host = os.environ.get("LMCACHE_TEST_HOST", "127.0.0.1")
        env = dict(os.environ)
        if "LMCACHE_TEST_SERVER_NIC" in env:
            env["UCX_NET_DEVICES"] = env["LMCACHE_TEST_SERVER_NIC"]
        self.process = subprocess.Popen(
            [sys.executable, file_server.__file__, folder, host, "0", "40", ready],
            env=env,
        )
        deadline = time.monotonic() + 60
        while not (ready.exists() and ready.read_text()):
            assert self.process.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)
        self.reader = RemoteFileReader(
            host, int(ready.read_text()), 32, timeout_s, through_host
        )
        self.raw = torch.zeros(256 * MIB + PAGE, dtype=torch.uint8, device="cuda")
        skip = -self.raw.data_ptr() % PAGE
        self.buffer = self.raw[skip : skip + 256 * MIB]
        self.region = self.reader.register_region(self.buffer)

    def file(self, name, size):
        data = os.urandom(size)
        (self.folder / name).write_bytes(data)
        os.sync()
        return data

    def read(self, *targets, timeout=60):
        read = self.reader.read_many(self.region, targets)
        deadline = time.monotonic() + timeout
        while not read.is_finished():
            assert time.monotonic() < deadline, "the read never stopped"
            time.sleep(1e-3)
        return read.succeeded()

    def close(self):
        self.process.send_signal(signal.SIGCONT)
        self.process.kill()
        self.process.wait()


@pytest.fixture
def folder():
    # Standard
    import pathlib
    import shutil
    import tempfile

    path = pathlib.Path(tempfile.mkdtemp(dir=os.environ["LMCACHE_GDS_TEST_DIR"]))
    yield path
    shutil.rmtree(path)


@pytest.mark.parametrize("through_host", [False, True])
def test_every_byte_lands_at_its_offset(folder, through_host):
    setup = Setup(folder, through_host)
    try:
        targets, expected, offset = [], [], PAGE
        for i, size in enumerate([100, PAGE, 8 * MIB, 33 * MIB + 5, 32 * MIB]):
            expected.append(setup.file(str(i), size))
            targets.append(FileTarget(f"/anywhere/{i}", size, offset))
            offset += -(-size // PAGE) * PAGE + PAGE
        for _ in range(3):
            setup.buffer.zero_()
            assert setup.read(*targets)
            for target, data in zip(targets, expected, strict=True):
                got = setup.buffer[target.offset : target.offset + target.size]
                assert got.cpu().numpy().tobytes() == data
    finally:
        setup.close()


def test_missing_and_short_files_fail_and_the_next_read_works(folder):
    setup = Setup(folder)
    try:
        data = setup.file("good", 5 * MIB)
        assert not setup.read(FileTarget("missing", PAGE, 0))
        assert not setup.read(FileTarget("good", 9 * MIB, 0))
        assert setup.read(FileTarget("good", 5 * MIB, 0))
        assert setup.buffer[: 5 * MIB].cpu().numpy().tobytes() == data
    finally:
        setup.close()


def test_a_server_that_stops_answering_fails_the_read_then_recovers(folder):
    setup = Setup(folder, timeout_s=1.0)
    try:
        setup.file("good", 64 * MIB)
        target = FileTarget("good", 64 * MIB, 0)
        assert setup.read(target)
        setup.process.send_signal(signal.SIGSTOP)
        assert not setup.read(target, timeout=20)
        setup.process.send_signal(signal.SIGCONT)
        assert setup.read(target)
    finally:
        setup.close()


def test_a_server_killed_mid_read_fails_the_read(folder):
    setup = Setup(folder)
    try:
        setup.file("good", 200 * MIB)
        target = FileTarget("good", 200 * MIB, 0)
        assert setup.read(target)
        reads = [setup.reader.read_many(setup.region, [target]) for _ in range(20)]
        time.sleep(0.02)
        setup.process.kill()
        deadline = time.monotonic() + 60
        while not all(read.is_finished() for read in reads):
            assert time.monotonic() < deadline, "a read never stopped"
            time.sleep(0.01)
        assert not reads[-1].succeeded()
    finally:
        setup.close()
