"""Hardened zero-sudo sandbox using systemd-run cgroup v2 + bubblewrap in /dev/shm."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SANDBOX_ROOT = Path("/dev/shm/decomp-verify")


@dataclass
class ExecResult:
    returncode: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False


def ensure_sandbox_root() -> Path:
    SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    return SANDBOX_ROOT


def make_workdir(prefix: str = "run_") -> Path:
    ensure_sandbox_root()
    d = SANDBOX_ROOT / f"{prefix}{uuid.uuid4().hex[:12]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleanup_workdir(path: Path) -> None:
    try:
        shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


_USE_SYSTEMD_SCOPE: Optional[bool] = None


def _has_systemd_user_scope() -> bool:
    global _USE_SYSTEMD_SCOPE
    if _USE_SYSTEMD_SCOPE is None:
        try:
            r = subprocess.run(
                ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=256M", "--", "true"],
                capture_output=True,
                timeout=5,
            )
            _USE_SYSTEMD_SCOPE = (r.returncode == 0)
        except Exception:
            _USE_SYSTEMD_SCOPE = False
    return _USE_SYSTEMD_SCOPE


def run_sandboxed(
    cmd: list[str],
    workdir: Path,
    *,
    timeout_s: float = 5.0,
    memory_max: str = "512M",
    tasks_max: int = 32,
    env: Optional[dict[str, str]] = None,
    stdin_bytes: Optional[bytes] = None,
    use_cgroup: bool = True,
) -> ExecResult:
    """Run a command inside an isolated bwrap namespace (+ cgroup2 memory/task limits).

    Security guarantees:
    - /home, /etc, /var, /root are NOT mounted (invisible).
    - --unshare-all creates isolated network, pid, ipc, uts, mount namespaces.
    - --clearenv removes all host environment variables (secrets/tokens).
    - Only `workdir` is writable (mounted as /work).
    - cgroup v2 MemoryMax enforces physical RAM ceiling compatibly with ASan.
    """
    bwrap_cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        "--tmpfs", "/tmp",
        "--dev", "/dev",
        "--proc", "/proc",
        "--bind", str(workdir), "/work",
        "--chdir", "/work",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "ASAN_OPTIONS", "detect_leaks=0:abort_on_error=1:allocator_may_return_null=1:symbolize=0",
        "--setenv", "UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=0",
    ]
    # On Debian/Ubuntu aarch64, /lib64 may exist as symlink or dir; bind if present
    if Path("/lib64").exists():
        bwrap_cmd += ["--ro-bind", "/lib64", "/lib64"]
    if env:
        for k, v in env.items():
            bwrap_cmd += ["--setenv", k, v]
    bwrap_cmd += ["--"] + cmd

    full_cmd = bwrap_cmd
    if use_cgroup and _has_systemd_user_scope():
        full_cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "-q",
            "-p", f"MemoryMax={memory_max}",
            "-p", "MemorySwapMax=0",
            "-p", f"TasksMax={tasks_max}",
            "--",
        ] + bwrap_cmd

    try:
        proc = subprocess.run(
            full_cmd,
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout_s,
        )
        return ExecResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as e:
        return ExecResult(
            returncode=-9,
            stdout=e.stdout or b"",
            stderr=e.stderr or b"",
            timed_out=True,
        )


def run_sandboxed_compile(
    cmd: list[str],
    workdir: Path,
    *,
    timeout_s: float = 12.0,
    memory_max: str = "1024M",
    tasks_max: int = 64,
) -> ExecResult:
    """Compile untrusted C code inside bwrap so host files (/home, /etc, secrets) are invisible to clang/gcc."""
    wprefix = str(workdir.resolve())
    wraw = str(workdir)
    mapped_cmd: list[str] = []
    for arg in cmd:
        if arg.startswith(wprefix + "/"):
            mapped_cmd.append("/work/" + arg[len(wprefix) + 1 :])
        elif arg.startswith(wraw + "/"):
            mapped_cmd.append("/work/" + arg[len(wraw) + 1 :])
        elif arg == wprefix or arg == wraw:
            mapped_cmd.append("/work")
        else:
            mapped_cmd.append(arg)
    return run_sandboxed(
        mapped_cmd,
        workdir,
        timeout_s=timeout_s,
        memory_max=memory_max,
        tasks_max=tasks_max,
        use_cgroup=False,
    )
