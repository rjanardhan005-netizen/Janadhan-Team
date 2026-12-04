"""Resumable, SHA256-verified model downloader for PhytoSim-AI.

Downloads:
- Trained vision checkpoints (`best.pt`, `severity_experimental.pt`) from GitHub Release `v1.0.0`.
- External `Qwen2.5-1.5B-Instruct` Q4_K_M GGUF from Hugging Face.

Uses only the Python standard library so it works cleanly before pip dependencies are installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = APP_ROOT / "models" / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def check_disk_space(target_dir: Path, required_bytes: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    if free_bytes < required_bytes + 128 * 1024 * 1024:
        raise RuntimeError(
            f"Insufficient disk space: need {(required_bytes / 1024**2):.1f} MB (+128 MB buffer), "
            f"available {(free_bytes / 1024**2):.1f} MB."
        )


def _format_mb(n: int) -> str:
    return f"{n / (1024 * 1024):.1f} MB"


def download_with_resume(url: str, dest: Path, expected_sha256: str, expected_size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        actual = sha256_file(dest)
        if actual.lower() == expected_sha256.lower():
            print(f"[SKIP] Verified existing {dest.relative_to(APP_ROOT)} (sha256={actual[:12]}...)")
            return
        print(f"[WARN] Checksum mismatch for existing {dest.relative_to(APP_ROOT)}; keeping backup and re-downloading.")

    part = dest.with_name(dest.name + ".part")
    existing_part = part.stat().st_size if part.is_file() else 0
    needed = max(0, expected_size - existing_part)
    check_disk_space(dest.parent, needed)

    headers = {"User-Agent": "PhytoSim-AI-Downloader/1.0"}
    mode = "wb"
    if existing_part > 0:
        headers["Range"] = f"bytes={existing_part}-"
        mode = "ab"
        print(f"[RESUME] {dest.name} from {_format_mb(existing_part)}")
    else:
        print(f"[GET] {dest.name} <- {url}")

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if existing_part > 0 and status != 206:
                existing_part = 0
                mode = "wb"
            total_hdr = resp.headers.get("Content-Length")
            total = (existing_part + int(total_hdr)) if total_hdr and total_hdr.isdigit() else expected_size
            downloaded = existing_part
            last_pct = -1
            with part.open(mode) as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    pct = int((downloaded * 100) / max(total, 1))
                    if pct != last_pct and (pct % 10 == 0 or downloaded >= total):
                        print(f"  {dest.name}: {_format_mb(downloaded)} / {_format_mb(total)} ({min(pct, 100)}%)")
                        last_pct = pct
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Download failed for {url}: {exc}. Partial file preserved at {part.name}.") from exc

    actual_sha = sha256_file(part)
    if actual_sha.lower() != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 verification failed for {dest.name}: expected {expected_sha256}, got {actual_sha}. "
            "Corrupt partial file removed; existing valid files were not overwritten."
        )

    part.replace(dest)
    print(f"[OK] Verified & installed {dest.relative_to(APP_ROOT)} (sha256={actual_sha[:12]}...)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify PhytoSim-AI models.")
    parser.add_argument("--vision-only", action="store_true", help="Download only vision checkpoints")
    parser.add_argument("--skip-qwen", action="store_true", help="Skip Qwen2.5-1.5B-Instruct GGUF download")
    parser.add_argument("--verify-only", action="store_true", help="Only verify SHA256 of existing local models")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    hf_mirror = os.environ.get("PHYTOSIM_HF_ENDPOINT", "").strip()

    failures: list[str] = []
    for entry in manifest.get("models", []):
        comp = entry.get("component", "")
        if (args.vision_only or args.skip_qwen) and comp == "AKM":
            continue
        dest = APP_ROOT / entry["path"]
        expected_sha = entry["sha256"]
        expected_size = int(entry.get("size_bytes", 0))

        if args.verify_only:
            if not dest.is_file():
                print(f"[MISSING] {entry['path']}")
                if entry.get("required"):
                    failures.append(entry["path"])
                continue
            actual = sha256_file(dest)
            ok = actual.lower() == expected_sha.lower()
            print(f"[{'OK' if ok else 'BAD_SHA'}] {entry['path']} ({actual[:12]}...)")
            if not ok:
                failures.append(entry["path"])
            continue

        url = entry["url"]
        if entry.get("source") == "huggingface" and hf_mirror:
            url = url.replace("https://huggingface.co", hf_mirror.rstrip("/"))
        try:
            download_with_resume(url, dest, expected_sha, expected_size)
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            failures.append(entry["path"])

    if failures:
        print(f"[FAIL] Model step had issues with: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("[DONE] All selected models verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
