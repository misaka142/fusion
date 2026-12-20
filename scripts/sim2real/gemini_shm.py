"""Gemini 335 Linux latest-frame mailbox, shared by Python 3.11 and 3.8.

The server owns the file. Readers never unlink it. Nonblocking flock protects
both header and pixels on ARM, without assuming atomic NumPy writes. A slow
reader costs the producer a frame, never a wait.
"""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import stat
import struct
import tempfile
import time

import numpy as np


def default_path():
    return Path("/dev/shm") / f"fusion-gemini335-{os.getuid()}.v1"


# Original rectified 848x480 K, even-pixel depth (millimetres) and BGR.
_MAGIC = b"G335RGB1"
_HEADER = struct.Struct("<8sQQQd9d")
_DEPTH = _HEADER.size
_BGR = _DEPTH + 424 * 240 * 2
_SIZE = _BGR + 424 * 240 * 3


class Mailbox:
    def __init__(self, path=None, *, writer=False):
        import fcntl
        self.lock = fcntl
        self.path = Path(path) if path else default_path()
        self.writer = writer
        if writer:
            # Never truncate an inode that is mapped by a previous reader.
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".gemini335-")
            self.file = os.fdopen(fd, "r+b")
            try:
                self.file.truncate(_SIZE)
                self.buf = mmap.mmap(fd, _SIZE, access=mmap.ACCESS_WRITE)
                os.replace(tmp, self.path)
            except BaseException:
                self.file.close()
                Path(tmp).unlink(missing_ok=True)
                raise
        else:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            self.file = os.fdopen(fd, "rb")
            try:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_mode & 0o077 or info.st_size != _SIZE):
                    raise ValueError("Invalid Gemini shared memory file")
                self.buf = mmap.mmap(fd, _SIZE, access=mmap.ACCESS_READ)
            except BaseException:
                self.file.close()
                raise

    def _try_lock(self, exclusive):
        flag = self.lock.LOCK_EX if exclusive else self.lock.LOCK_SH
        try:
            self.lock.flock(self.file, flag | self.lock.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def publish(self, seq, stamps, captured, K, depth_mm, bgr):
        if (not self.writer or depth_mm.shape != (480, 848) or depth_mm.dtype != np.uint16
                or bgr.shape != (480, 848, 3) or bgr.dtype != np.uint8):
            raise ValueError("Gemini mailbox requires 848x480 BGR8 + Y16 mm")
        if not self._try_lock(True):
            return False
        try:
            self.buf[:8] = bytes(8)
            np.ndarray((240, 424), "<u2", self.buf, _DEPTH)[:] = depth_mm[::2, ::2]
            np.ndarray((240, 424, 3), "u1", self.buf, _BGR)[:] = bgr[::2, ::2]
            _HEADER.pack_into(self.buf, 0, _MAGIC, seq, *stamps, captured, *K.flat)
            return True
        finally:
            self.lock.flock(self.file, self.lock.LOCK_UN)

    def read(self, previous, color):
        if not self._try_lock(False):
            return None
        try:
            magic, seq, rgb_us, depth_us, captured, *k = _HEADER.unpack_from(self.buf)
            if magic != _MAGIC:
                if not seq and previous is None:
                    return None
                raise RuntimeError("Incomplete Gemini shared frame")
            if not 0 <= time.monotonic() - captured < 0.20:
                raise RuntimeError("Stale Gemini shared frame")
            stamp = (seq, rgb_us, depth_us)
            if stamp == previous:
                return None
            depth = np.ndarray((240, 424), "<u2", self.buf, _DEPTH).copy()
            rgb = None
            if color:
                bgr = np.ndarray((240, 424, 3), "u1", self.buf, _BGR)
                rgb = bgr[:, :, ::-1].copy()
            return stamp, captured, np.asarray(k).reshape(3, 3), depth, rgb
        finally:
            self.lock.flock(self.file, self.lock.LOCK_UN)

    def close(self):
        if self.file.closed:
            return
        self.buf.close()
        if self.writer:
            try:
                if os.path.samestat(self.path.stat(), os.fstat(self.file.fileno())):
                    self.path.unlink()
            except FileNotFoundError:
                pass
        self.file.close()


class HeadPublisher:
    """Optional producer. A mailbox error must not stop the existing service."""
    def __init__(self):
        self.box = None
        self.failed = False

    def publish(self, *args):
        if self.failed:
            return
        try:
            if self.box is None:
                self.box = Mailbox(writer=True)
            self.box.publish(*args)
        except Exception as exc:
            self.failed = True
            print(f"[Gemini SHM] disabled: {exc}", flush=True)

    def close(self):
        if self.box is not None:
            self.box.close()
