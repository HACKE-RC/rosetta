"""Offline libFuzzer coverage-guided corpus generator & adversarial differential fuzzer."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Optional

from decomp_verify.harness import (
    COMMON_C_HEADERS,
    _wrap_c_unit,
    generate_libfuzzer_target_c,
    generate_seeded_inputs,
)
from decomp_verify.sandbox import cleanup_workdir, make_workdir
from decomp_verify.signatures import FuncSignature


def fuzz_reference_corpus(
    ref_code: str,
    sig: FuncSignature,
    *,
    extra_deps: str = "",
    max_total_time_s: int = 2,
    max_corpus_size: int = 40,
    seed: int = 42,
) -> tuple[list[bytes], list[bytes]]:
    """Run clang -fsanitize=fuzzer,address briefly on reference to harvest high-coverage inputs.

    Deterministically splits harvested corpus into disjoint (corpus_train, corpus_eval) (~60/40).
    Falls back cleanly to structured seeded inputs if libFuzzer fails to compile or hits early crash.
    """
    wdir = make_workdir("fuzz_")
    try:
        corpus_dir = wdir / "corpus"
        corpus_dir.mkdir()
        # Seed libFuzzer with compact boundary cases
        for idx, b in enumerate(generate_seeded_inputs(seed, n_inputs=8, include_boundaries=True)):
            (corpus_dir / f"seed_{idx:02d}").write_bytes(b)

        ref_wrapped = _wrap_c_unit(ref_code, sig, func_symbol="target_fn", extra_deps=extra_deps)
        fuzz_driver = generate_libfuzzer_target_c(sig, func_symbol="target_fn", extra_deps=extra_deps)

        ref_c = wdir / "ref.c"
        drv_c = wdir / "fuzz_drv.c"
        fuzzer_bin = wdir / "fuzzer"
        ref_c.write_text(ref_wrapped, encoding="utf-8")
        drv_c.write_text(fuzz_driver, encoding="utf-8")

        cc = subprocess.run(
            [
                "clang",
                "-O1",
                "-w",
                "-fsanitize=fuzzer,address",
                "-fno-omit-frame-pointer",
                str(ref_c),
                str(drv_c),
                "-lm",
                "-o", str(fuzzer_bin),
            ],
            capture_output=True,
            timeout=15,
        )
        if cc.returncode == 0:
            env = {
                "PATH": "/usr/bin:/bin",
                "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=1:symbolize=0",
            }
            try:
                subprocess.run(
                    [
                        str(fuzzer_bin),
                        str(corpus_dir),
                        f"-max_total_time={max_total_time_s}",
                        "-max_len=160",
                        "-timeout=1",
                        "-rss_limit_mb=512",
                        "-ignore_crashes=1",
                        "-ignore_timeouts=1",
                        "-ignore_ooms=1",
                        f"-artifact_prefix={wdir}/",
                    ],
                    capture_output=True,
                    timeout=max_total_time_s + 5,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                pass

        # Deduplicate harvested corpus bytes
        seen: set[bytes] = set()
        items: list[bytes] = []
        for f in sorted(corpus_dir.iterdir()):
            if f.is_file():
                data = f.read_bytes()
                if data and len(data) <= 256 and data not in seen:
                    seen.add(data)
                    items.append(data)

        # Ensure minimum corpus size with deterministic random inputs
        if len(items) < 24:
            for b in generate_seeded_inputs(seed + 1337, n_inputs=32, include_boundaries=False):
                if b not in seen:
                    seen.add(b)
                    items.append(b)
                if len(items) >= 32:
                    break

        # Cap & deterministically split into disjoint train (60%) / eval (40%) by sha256
        items.sort(key=lambda x: hashlib.sha256(x).hexdigest())
        items = items[:max_corpus_size]
        split_pt = max(8, int(len(items) * 0.6))
        return items[:split_pt], items[split_pt:]
    finally:
        cleanup_workdir(wdir)
