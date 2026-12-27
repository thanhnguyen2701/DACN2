"""Colab process logging and stable raw-data cache identity (no torch import)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


def data_signature(inventory: dict) -> str:
    """Changing the code archive must not invalidate identical staged data."""
    shards = inventory.get("data", {}).get("shards", [])
    identity = [{key: shard[key] for key in ("path", "sha256", "bytes", "files")} for shard in shards]
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_logged(command: list[str], log_path: str | Path, *, cwd: str | Path) -> subprocess.CompletedProcess:
    """Stream combined stdout/stderr into notebook output and an append-only log."""
    log_path, cwd = Path(log_path).resolve(), Path(cwd).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONPATH"] = str(cwd) + os.pathsep + environment.get("PYTHONPATH", "")
    tail = deque(maxlen=40)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        header = "\n" + json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                    "command": [str(part) for part in command], "cwd": str(cwd)}, ensure_ascii=False) + "\n"
        log.write(header)
        log.flush()
        print(f"Log: {log_path}", flush=True)
        process = subprocess.Popen(command, cwd=cwd, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace", bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                tail.append(line)
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            log.write("Process interrupted; completed-epoch checkpoints retained.\n")
            log.flush()
            raise
        finally:
            process.stdout.close()
        log.write(f"Exit code: {code}\n")
        log.flush()
    if code:
        raise RuntimeError(f"Tiến trình kết thúc với mã {code}. Traceback đầy đủ ở {log_path}\n"
                           + "".join(tail))
    return subprocess.CompletedProcess(command, code)
