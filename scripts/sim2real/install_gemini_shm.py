"""Install the optional publisher into the matching PC2 camera service. No restart."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile


def patch_server(source):
    if "fusion_gemini_shm" in source:
        raise ValueError("Publisher already installed")
    start = source.index("    def _capture_gemini(self)")
    end = source.index("    def _fresh_head(", start)
    body = source[start:end]
    changes = (
        ("        import pyorbbecsdk as ob\n",
         "        import pyorbbecsdk as ob\n"
         "        from fusion_gemini_shm import HeadPublisher\n"
         "        publisher = HeadPublisher()\n"),
        ("                fs = pipe.wait_for_frames(500)\n",
         "                fs = pipe.wait_for_frames(500)\n"
         "                received = time.monotonic()\n"),
        ("                    self._head_cond.notify_all()\n",
         "                    self._head_cond.notify_all()\n"
         "                if depth_mm is not None:\n"
         "                    publisher.publish(self._head_seq, previous, received, K, depth_mm, frame)\n"),
        ("            pipe.stop()\n", "            pipe.stop()\n            publisher.close()\n"),
    )
    for before, after in changes:
        if body.count(before) != 1:
            raise ValueError(f"Unexpected camera service layout: {before.strip()}")
        body = body.replace(before, after)
    result = source[:start] + body + source[end:]
    compile(result, "g1_onboard_server.py", "exec")
    return result


def install(folder, apply):
    server = folder / "g1_onboard_server.py"
    writer = folder / "fusion_gemini_shm.py"
    backup = folder / "g1_onboard_server.py.before-fusion-shm"
    original = server.read_text()
    result = patch_server(original)
    if not apply:
        print("Camera loop compatible. No files changed.")
        return
    if backup.exists() or writer.exists():
        raise FileExistsError("Keep the previous backup and inspect the installed publisher first")
    module = Path(__file__).with_name("gemini_shm.py")
    compile(module.read_text(), str(module), "exec")
    shutil.copy2(server, backup)
    shutil.copy2(module, writer)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        new = Path(tmp) / server.name
        new.write_text(result)
        shutil.copymode(server, new)
        if backup.read_text() != original or server.read_text() != original:
            raise RuntimeError("Server changed during installation")
        os.replace(new, server)
    print(f"Backup: {backup}. Service not restarted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    install(Path.home() / "g1-bringup", parser.parse_args().apply)
