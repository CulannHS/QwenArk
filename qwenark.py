#!/usr/bin/env python3
"""
QwenArk - a resumable, self-diagnosing archiver for Hugging Face models.

Point it at a list of model repositories and it pulls them down to a local
folder: resumable, Ctrl-C safe, drive-portable, and it tells you *why* when
something goes wrong instead of failing silently.

Built for people who want to hold their own local copies of open-weight models
(Qwen and anything else on the Hub) rather than depending on them staying
reachable. Pulls the full safetensors masters by default, so you can quantize
to GGUF or any future format yourself with llama.cpp.

--------------------------------------------------------------------------------
QUICK START
    pip install -U huggingface_hub hf_xet

    # 1) tell it what to pull: copy the example list and edit it
    copy models.example.txt models.txt        # Windows
    cp   models.example.txt models.txt        # macOS / Linux

    # 2) preflight - checks your environment and every repo, downloads NOTHING
    python qwenark.py --check

    # 3) pull
    python qwenark.py

MODES / FLAGS
    --check            Environment + per-repo preflight. No downloads. Prints
                       your huggingface_hub version, whether the Xet backend is
                       active, whether you're logged in, and per repo:
                       EXISTS / NOT FOUND / GATED / ERROR. Run this first.
    --estimate         Query the total download size of the set. No downloads.
    (no flag)          Pull everything in the list (resumable, Ctrl-C safe).
    --retry-errors     Re-pull only repos that errored on a previous run.
    --no-xet           Disable the Xet transfer backend for the whole run.
                       Try this if downloads stall or die after a
                       huggingface_hub update.
    --models FILE      Load the repo list from FILE (default: ./models.txt).
    --dest PATH        Where to store the archive. Default: a ModelArchive
                       folder beside this script, wherever it lives.
                       (Also settable via the QWENARK_DEST environment var.)
    --help             Show this text.

MODELS FILE FORMAT (one repo per line)
    Qwen/Qwen3.5-4B
    Qwen/Qwen3-Embedding-8B | a note about why you want it
    # lines starting with # are ignored
    SomeOrg/Some-Model-GGUF            # '-GGUF' in the name -> pulls a few
                                       # quant levels only, not every file
--------------------------------------------------------------------------------
MIT licensed. Built by The Codeforged One.
"""

import os
import sys
from pathlib import Path

# ---- flags that must be read BEFORE importing huggingface_hub ----
ARGS = sys.argv[1:]
NO_XET = "--no-xet" in ARGS
if NO_XET:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
else:
    # keep Xet available but don't force the high-performance path (a stall source)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "0")

import json
import time
import shutil
import threading
from datetime import datetime, timezone

from huggingface_hub import HfApi, snapshot_download
import huggingface_hub as _hfh
try:
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
except Exception:
    class GatedRepoError(Exception): ...
    class RepositoryNotFoundError(Exception): ...


try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()


# ============================== CONFIG =====================================
MIN_FREE_GB           = 50     # stop BEFORE the drive drops below this
MAX_WORKERS           = 8
PROGRESS_INTERVAL_SEC = 15     # heartbeat interval while a repo downloads

# Used only if no models.txt and no --models file is found. Edit freely, or
# (better) keep your list in models.txt so updates to this file don't clobber it.
DEFAULT_MODELS = [
    ("Qwen/Qwen3.5-4B", "example - replace me via models.txt", "master"),
]

# When a repo is a pre-made GGUF, keep only these (a few quant levels, not all).
GGUF_PATTERNS = ["*Q4_K_M*", "*Q5_K_M*", "*Q8_0*", "*.json", "*tokenizer*", "*.txt"]
# ===========================================================================


def _resolve_dest() -> Path:
    """Archive location. Default: a 'ModelArchive' folder beside this script,
    wherever it lives, so moving the folder to another drive moves the archive
    with it. Override with --dest "PATH", --dest=PATH, or env QWENARK_DEST."""
    for i, a in enumerate(sys.argv):
        if a == "--dest" and i + 1 < len(sys.argv):
            return Path(sys.argv[i + 1]).expanduser()
        if a.startswith("--dest="):
            return Path(a.split("=", 1)[1]).expanduser()
    env = os.environ.get("QWENARK_DEST")
    if env:
        return Path(env).expanduser()
    return SCRIPT_DIR / "ModelArchive"


DEST     = _resolve_dest()
MANIFEST = DEST / "_manifest.json"
LOGFILE  = DEST / "_archive.log"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        DEST.mkdir(parents=True, exist_ok=True)
        with open(LOGFILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass  # if the drive is the problem, console output still shows it


def human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024
    return f"{nbytes:.1f}PB"


def free_gb(path: Path) -> float:
    _, _, free = shutil.disk_usage(path)
    return free / (1024 ** 3)


def load_manifest() -> dict:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_manifest(m: dict) -> None:
    try:
        MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf-8")
    except Exception as e:
        log(f"WARN could not write manifest: {e}")


def local_dir_for(repo_id: str) -> Path:
    return DEST / repo_id.replace("/", "__")


# ----------------------------- MODEL LIST ----------------------------------
def parse_models_file(path: Path) -> list:
    items = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "|" in line:
            repo, note = line.split("|", 1)
            repo, note = repo.strip(), note.strip()
        else:
            repo, note = line, ""
        kind = "gguf" if "gguf" in repo.lower() else "master"
        items.append((repo, note, kind))
    return items


def load_models() -> list:
    for i, a in enumerate(sys.argv):
        if a == "--models" and i + 1 < len(sys.argv):
            return parse_models_file(Path(sys.argv[i + 1]))
        if a.startswith("--models="):
            return parse_models_file(Path(a.split("=", 1)[1]))
    local = SCRIPT_DIR / "models.txt"
    if local.exists():
        return parse_models_file(local)
    return list(DEFAULT_MODELS)


# ----------------------------- PROGRESS ------------------------------------
def local_progress(target: Path) -> tuple:
    finished_bytes = unfinished_bytes = finished_files = active_files = 0
    for root, dirs, files in os.walk(target):
        try:
            in_cache = ".cache" in Path(root).relative_to(target).parts
        except Exception:
            in_cache = False
        for name in files:
            path = Path(root) / name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if in_cache:
                if name.endswith(".incomplete"):
                    unfinished_bytes += size
                    active_files += 1
            elif not path.is_symlink():
                finished_bytes += size
                finished_files += 1
    return finished_bytes + unfinished_bytes, finished_files, active_files


def progress_heartbeat(target: Path, started: float, stop: threading.Event) -> None:
    baseline, _, _ = local_progress(target)
    previous = baseline
    previous_time = started
    while not stop.wait(PROGRESS_INTERVAL_SEC):
        now = time.monotonic()
        current, finished, active = local_progress(target)
        delta = max(0, current - previous)
        gained = max(0, current - baseline)
        speed = delta / max(1, now - previous_time)
        state = "transferring" if delta else "waiting / no disk growth"
        log(f"LIVE {state}: {human(current)} on disk "
            f"(+{human(gained)} this run, {human(speed)}/s recent); "
            f"{finished} finished files, {active} active; "
            f"elapsed {int(now - started)}s")
        previous, previous_time = current, now


def repo_size_bytes(api: HfApi, repo_id: str) -> int:
    try:
        info = api.model_info(repo_id, files_metadata=True)
        return sum(getattr(s, "size", 0) or 0 for s in (info.siblings or []))
    except Exception:
        return 0


# ----------------------------- DIAGNOSTICS ---------------------------------
def env_report(api: HfApi) -> None:
    log("---- ENVIRONMENT ----")
    log(f"python            {sys.version.split()[0]}")
    log(f"huggingface_hub   {getattr(_hfh, '__version__', '?')}")
    try:
        import hf_xet
        xet_ver = getattr(hf_xet, "__version__", "installed")
    except Exception:
        xet_ver = "NOT INSTALLED"
    backend = "DISABLED (--no-xet)" if os.environ.get("HF_HUB_DISABLE_XET") == "1" else "enabled"
    log(f"hf_xet            {xet_ver}   (backend {backend})")
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        who = api.whoami()
        log(f"auth              logged in as {who.get('name', '?')}")
    except Exception:
        log(f"auth              {'token in env (unverified)' if tok else 'NOT logged in (anonymous)'}")
    try:
        log(f"dest              {DEST}   free {free_gb(DEST):.0f}GB")
    except Exception as e:
        log(f"dest              {DEST}   UNREACHABLE: {type(e).__name__}: {e}")
    log("---------------------")


def classify(api: HfApi, repo_id: str) -> str:
    try:
        api.model_info(repo_id)
        return "EXISTS"
    except GatedRepoError:
        return "GATED (login/accept terms)"
    except RepositoryNotFoundError:
        return "NOT FOUND (stale name?)"
    except Exception as e:
        el = str(e).lower()
        if "401" in el or "403" in el or "gated" in el or "awaiting" in el:
            return "GATED (login/accept terms)"
        if "404" in el or "not found" in el or "not exist" in el:
            return "NOT FOUND (stale name?)"
        return f"ERROR ({type(e).__name__}: {str(e)[:100]})"


def preflight(api: HfApi, items: list) -> None:
    env_report(api)
    if not items:
        log("No models configured. Add them to models.txt (see models.example.txt) "
            "or pass --models FILE.")
        return
    log("---- REPO PREFLIGHT (no downloads) ----")
    ok = bad = 0
    for repo_id, note, kind in items:
        status = classify(api, repo_id)
        ok += (status == "EXISTS")
        bad += (status != "EXISTS")
        log(f"  [{status:28s}] {repo_id:40s} {note}")
    log("---------------------------------------")
    log(f"  {ok} reachable, {bad} not.")
    log("  NOT FOUND = fix the name.  GATED = log in / accept terms.")
    log("  If ALL rows are ERROR, it's network/proxy/auth, not the names.")


def estimate(api: HfApi, items: list) -> None:
    log("Sizing the set...")
    total = 0
    for repo_id, note, kind in items:
        b = repo_size_bytes(api, repo_id)
        total += b
        log(f"  {repo_id:42s} {human(b)}   {note}")
    log("------------------------------------------")
    try:
        log(f"  TOTAL: {human(total)}    (free on drive: {free_gb(DEST):.0f}GB)")
    except Exception:
        log(f"  TOTAL: {human(total)}")


# ----------------------------- PULL ----------------------------------------
def pull_one(repo_id: str, note: str, kind: str, manifest: dict) -> None:
    if manifest.get(repo_id, {}).get("status") == "complete":
        log(f"SKIP (done): {repo_id}")
        return
    free = free_gb(DEST)
    if free < MIN_FREE_GB:
        log(f"STOP: free {free:.1f}GB below floor {MIN_FREE_GB}GB. Halting before {repo_id}.")
        raise SystemExit(0)

    target = local_dir_for(repo_id)
    target.mkdir(parents=True, exist_ok=True)
    patterns = GGUF_PATTERNS if kind == "gguf" else None
    log(f"PULL [{kind:6s}] {repo_id}   (free {free:.0f}GB, Xet={'off' if NO_XET else 'on'})")
    t0 = time.monotonic()
    stop = threading.Event()
    monitor = threading.Thread(target=progress_heartbeat, args=(target, t0, stop), daemon=True)
    try:
        monitor.start()
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=str(target),
            allow_patterns=patterns,
            max_workers=MAX_WORKERS,
        )
        size = sum(
            p.stat().st_size for p in target.rglob("*")
            if p.is_file() and ".cache" not in p.relative_to(target).parts
        )
        manifest[repo_id] = {
            "note": note, "kind": kind, "status": "complete",
            "bytes": size, "human": human(size),
            "local_dir": str(target),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        save_manifest(manifest)
        log(f"DONE {repo_id}   {human(size)}   in {time.monotonic() - t0:.0f}s")
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        el = str(e).lower()
        hint = ""
        if "xet" in el:
            hint = "   >> looks Xet-related: re-run with  --no-xet"
        elif isinstance(e, RepositoryNotFoundError) or "404" in el or "not found" in el:
            hint = "   >> repo name looks stale/wrong"
        elif isinstance(e, GatedRepoError) or "401" in el or "403" in el or "gated" in el:
            hint = "   >> needs auth: huggingface-cli login, or accept the model's terms on the website"
        elif "connection" in el or "timeout" in el or "proxy" in el or "ssl" in el:
            hint = "   >> network failure, not the repo"
        manifest[repo_id] = {
            "note": note, "kind": kind, "status": "error",
            "error": str(e)[:500],
            "attempted_at": datetime.now(timezone.utc).isoformat(),
        }
        save_manifest(manifest)
        log(f"FAIL {repo_id}: {type(e).__name__}: {str(e)[:300]}{hint}")
    finally:
        stop.set()
        if monitor.is_alive():
            monitor.join()


def main() -> None:
    if "--help" in ARGS or "-h" in ARGS:
        print(__doc__)
        return

    api = HfApi()
    items = load_models()

    if "--check" in ARGS:
        preflight(api, items)
        return

    if "--estimate" in ARGS:
        env_report(api)
        estimate(api, items)
        return

    if not items:
        log("No models configured. Add them to models.txt (see models.example.txt) "
            "or pass --models FILE.")
        return

    env_report(api)
    try:
        DEST.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        log(f"FATAL: cannot create archive dir {DEST}: {type(e).__name__}: {e}")
        log('Fix: pass  --dest "X:\\Your\\Path"  (a drive that exists), or run from that drive.')
        return

    manifest = load_manifest()
    if "--retry-errors" in ARGS:
        items = [it for it in items if manifest.get(it[0], {}).get("status") == "error"]
        log(f"Retry mode: {len(items)} previously-errored repos.")

    log(f"Pull: {len(items)} repos.  Drive {DEST}  Free {free_gb(DEST):.0f}GB  "
        f"Floor {MIN_FREE_GB}GB  Xet={'off' if NO_XET else 'on'}")
    for repo_id, note, kind in items:
        pull_one(repo_id, note, kind, manifest)

    done   = sum(1 for v in manifest.values() if v.get("status") == "complete")
    errs   = [k for k, v in manifest.items() if v.get("status") == "error"]
    nbytes = sum(v.get("bytes", 0) for v in manifest.values() if v.get("status") == "complete")
    log("================ SUMMARY ================")
    log(f"Complete: {done} repos   {human(nbytes)}")
    log(f"Errors:   {len(errs)}")
    for e in errs:
        log(f"   {e}")
    log("========================================")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        pass
    except KeyboardInterrupt:
        log("Interrupted. Progress saved; re-run to resume.")
