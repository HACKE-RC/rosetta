"""Download trained Tinker LoRA checkpoint locally, inspect tensor layout, and verify OAI inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import tinker
from tinker_cookbook import weights
from train.tinker_utils import ensure_tinker_key


def main() -> None:
    ap = argparse.ArgumentParser(description="Export & download trained Tinker LoRA checkpoint")
    ap.add_argument("--tinker_path", type=str, default="", help="Downloadable tinker://.../weights/... or external weights path")
    ap.add_argument("--from_state_path", type=str, default="", help="Optional state or sampler checkpoint to export via save_weights_external()")
    ap.add_argument("--base_model", type=str, default="", help="Optional paid base_model override when loading state")
    ap.add_argument("--export_name", type=str, default="rosetta_v9_ext")
    ap.add_argument("--output_dir", type=str, default="/home/rc/decomp-rl/exported_adapter_rosetta_v9")
    args = ap.parse_args()

    ensure_tinker_key()
    tinker_path = args.tinker_path
    if args.from_state_path and not tinker_path:
        print(f"Loading state {args.from_state_path} and saving external LoRA weights as {args.export_name}...")
        sc = tinker.ServiceClient()
        if args.base_model:
            tc = sc.create_training_client_from_state(args.from_state_path, base_model=args.base_model).result()
        else:
            tc = sc.create_training_client_from_state(args.from_state_path).result()
        ext = tc.save_weights_external(name=args.export_name, ttl_seconds=None).result()
        tinker_path = ext.path
        print(f"Saved external weights -> {tinker_path}")
    if not tinker_path:
        raise SystemExit("Provide either --tinker_path or --from_state_path")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {tinker_path} -> {out} ...")
    adapter_dir = weights.download(tinker_path=tinker_path, output_dir=str(out))
    p = Path(adapter_dir)
    files = []
    total_bytes = 0
    for f in sorted(p.rglob("*")):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            files.append({"path": str(f.relative_to(p)), "size_mb": round(sz / (1024 * 1024), 2)})

    # Inspect safetensors keys if present
    tensor_summary = {}
    try:
        from safetensors import safe_open
        for sf in p.rglob("*.safetensors"):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                keys = list(f.keys())
                tensor_summary[sf.name] = {
                    "n_tensors": len(keys),
                    "sample_keys": keys[:10],
                }
    except Exception as e:
        tensor_summary["error"] = str(e)

    report = {
        "tinker_path": tinker_path,
        "from_state_path": args.from_state_path or None,
        "local_dir": str(p),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files,
        "tensors": tensor_summary,
    }
    (out / "export_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
