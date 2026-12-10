# QwenArk

**A resumable, self-diagnosing archiver for Hugging Face models.**

Point it at a list of model repositories and it pulls them down to a local
folder — resumable, Ctrl-C safe, drive-portable, and it tells you *why* when
something goes wrong instead of failing silently.

Built for people who want to hold their own local copies of open-weight models
(Qwen and anything else on the Hub) rather than depending on them staying
reachable. It pulls the full `safetensors` **masters** by default, so you can
quantize to GGUF — or any future format — yourself with
[llama.cpp](https://github.com/ggml-org/llama.cpp).

---

## Why

Download managers that just wrap `snapshot_download` tend to fail in ways that
look identical from the outside: a stale repo name, an expired token, a drive
that isn't mounted, or a transfer-backend hiccup all show up as *"it pulled
nothing."* QwenArk's whole job is to turn "nothing happened" into a specific,
named answer — and to never quietly fill your drive.

- **`--check` preflight** — before downloading a single byte, it reports your
  `huggingface_hub` version, whether the Xet backend is active, whether you're
  logged in, and then labels every repo **EXISTS / NOT FOUND / GATED / ERROR**.
- **Resumable & Ctrl-C safe** — stop any time; re-run and it picks up where it
  left off. A manifest tracks what's complete.
- **Won't nuke your drive** — stops *before* free space drops below a floor
  (default 50 GB).
- **Drive-portable** — the archive defaults to a folder beside the script,
  wherever the script lives. Move the folder to another drive and the archive
  moves with it. Override anytime with `--dest`.
- **Xet fallback** — one switch (`--no-xet`) to route around the Xet transfer
  backend if it stalls after a `huggingface_hub` update.
- **Plain-English failures** — every error is tagged with a hint (stale name /
  needs login / network / try `--no-xet`).

---

## Install

```bash
pip install -U huggingface_hub hf_xet
```

Python 3.8+. If a model is **gated**, log in first:

```bash
huggingface-cli login      # paste a token from huggingface.co/settings/tokens
```

---

## Quick start

```bash
# 1) tell it what to pull
cp models.example.txt models.txt        # (Windows: copy models.example.txt models.txt)
#    edit models.txt — one repo id per line

# 2) preflight: checks your environment and every repo, downloads NOTHING
python qwenark.py --check

# 3) size it (optional)
python qwenark.py --estimate

# 4) pull
python qwenark.py
```

---

## The models list

QwenArk reads its repo list, in priority order, from:

1. `--models FILE`
2. `./models.txt` (next to the script)
3. the built-in `DEFAULT_MODELS` in the script (just an example — replace it)

**Format** — one repository per line:

```text
Qwen/Qwen3.5-4B
Qwen/Qwen3-Embedding-8B | optional note about why you want it
# lines starting with '#' are comments
SomeOrg/Some-Model-GGUF            # a name containing 'GGUF' pulls only a few
                                   # quant levels, not every file in the repo
```

Keep your personal list in `models.txt` (git-ignored by default) so pulling
updates to the script never clobbers it.

---

## Flags

| Flag | What it does |
|------|--------------|
| `--check` | Environment + per-repo preflight. **No downloads.** Run this first. |
| `--estimate` | Query the total download size of the set. No downloads. |
| *(no flag)* | Pull everything in the list. Resumable, Ctrl-C safe. |
| `--retry-errors` | Re-pull only repos that errored on a previous run. |
| `--no-xet` | Disable the Xet transfer backend for the whole run. |
| `--models FILE` | Load the repo list from `FILE` (default: `./models.txt`). |
| `--dest PATH` | Where to store the archive (or set `QWENARK_DEST`). |
| `--help` | Show usage. |

---

## Where files go

By default the archive lands in a `ModelArchive/` folder **beside the script**.
Each repo gets its own subfolder (`Org/Name` → `Org__Name`). A `_manifest.json`
and `_archive.log` live at the archive root.

Send it somewhere else:

```bash
python qwenark.py --dest "X:\Models\Archive"     # Windows
python qwenark.py --dest "/mnt/big/models"        # Linux / macOS
# or, once:
setx QWENARK_DEST "X:\Models\Archive"             # Windows
export QWENARK_DEST="/mnt/big/models"             # Linux / macOS
```

---

## Reading `--check`

| Label | Meaning |
|-------|---------|
| `EXISTS` | Reachable. Good to pull. |
| `NOT FOUND (stale name?)` | The repo id is wrong or was renamed. Fix the line. |
| `GATED (login/accept terms)` | Real repo, but you must log in and/or accept its terms on the website. |
| `ERROR (...)` | Something else. **If *every* row is ERROR, it's your network/proxy/auth, not the names.** |

---

## Troubleshooting

- **"It pulls nothing / stalls."** Run `--check` first. If everything says
  `EXISTS` but a real pull hangs, re-run with `--no-xet`.
- **`FileNotFoundError` on the destination.** The target drive isn't mounted.
  Use `--dest` to point at a drive that exists.
- **A model is `GATED`.** `huggingface-cli login`, then accept the model's terms
  on its Hub page.
- **Drive filled and it stopped.** That's the floor doing its job. Free space or
  point `--dest` at a bigger drive and re-run — it resumes.

---

## Making GGUFs from the masters

QwenArk holds the masters so you're never locked to one quant format:

```bash
python llama.cpp/convert_hf_to_gguf.py <model_dir> --outfile model-f16.gguf
./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
```

---

## License

MIT — see [LICENSE](LICENSE). Use it, fork it, ship it.

Built by **The Codeforged One**.
