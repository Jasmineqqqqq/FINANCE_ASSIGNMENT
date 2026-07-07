# MLOps Task 0 — Rolling-Mean Signal Batch Job

A minimal, production-style batch job:

- **Reproducibility** — all knobs in `config.yaml`; `numpy.random.seed` set from config.
- **Observability** — structured logs to `run.log` + machine-readable `metrics.json`
  (written on success **and** on failure).
- **Deployment readiness** — slim Docker image, one-command run.

---

## Repo layout

```
mlops-task/
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json     # sample successful output
└── run.log          # sample log
```

---

## Step-by-step in VS Code (for beginners)

### 1. Install prerequisites (one time)
- Install **Python 3.9+**: <https://www.python.org/downloads/>. On Windows, tick “Add Python to PATH”.
- Install **VS Code**: <https://code.visualstudio.com/>.
- Install **Docker Desktop**: <https://www.docker.com/products/docker-desktop/>.
- In VS Code, open the Extensions panel (`Ctrl+Shift+X`) and install:
  - **Python** (Microsoft)
  - **Docker** (Microsoft)

### 2. Open the project
1. Put all files (`run.py`, `config.yaml`, `data.csv`, `requirements.txt`, `Dockerfile`, `README.md`) into a folder called `mlops-task`.
2. In VS Code: **File → Open Folder…** → select `mlops-task`.
3. Open a terminal inside VS Code: **Terminal → New Terminal** (`` Ctrl+` ``).

### 3. Create a virtual environment
In the VS Code terminal:

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

VS Code will prompt “We noticed a new environment, do you want to select it?” → **Yes**.

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the job locally
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

You should see the JSON metrics printed and two new files: `metrics.json`, `run.log`.

### 6. Run inside Docker
Make sure Docker Desktop is running, then:

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container prints the same metrics JSON to stdout and exits with code `0`.

### 7. Debug in VS Code (optional)
Press `F5`, choose **Python File**, and pick `run.py`. Add CLI args in `.vscode/launch.json`:

```json
{
  "name": "run.py",
  "type": "python",
  "request": "launch",
  "program": "${workspaceFolder}/run.py",
  "args": [
    "--input", "data.csv",
    "--config", "config.yaml",
    "--output", "metrics.json",
    "--log-file", "run.log"
  ]
}
```

---

## What each step of `run.py` does

1. **Parse CLI args** — `argparse` requires `--input`, `--config`, `--output`, `--log-file`. No paths are hard-coded.
2. **Set up logging** — writes to both `run.log` and stdout with ISO timestamps.
3. **Load + validate config** — `yaml.safe_load`; rejects missing keys, bad types, non-positive `window`, empty `version`.
4. **Seed** — `numpy.random.seed(cfg["seed"])` for determinism.
5. **Load + validate dataset** — checks file exists, non-empty, is valid CSV, and contains the `close` column.
6. **Rolling mean** — `close.rolling(window, min_periods=window).mean()`. The first `window - 1` rows have `NaN` and are forced to `signal = 0` (no full window ⇒ no confirmation). They are still counted in `rows_processed`.
7. **Signal** — `1` if `close > rolling_mean`, else `0`.
8. **Timing** — `time.perf_counter()` for end-to-end `latency_ms`.
9. **Write metrics** — exact keys required by the assignment (see below).
10. **Error guard** — any exception is logged with traceback and `metrics.json` is still written with the error schema; process exits `1`.

---

## Output schemas (exact keys)

**Success — `metrics.json`**

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 23.235,
  "seed": 42,
  "status": "success"
}
```

**Error — `metrics.json`**

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "ValueError: Config missing required keys: ['window']"
}
```

If the failure happens *before* the config is loaded, `version` falls back to `"unknown"`.

---

## Docker

`Dockerfile` uses `python:3.9-slim`, installs `requirements.txt`, copies `run.py`,
`config.yaml`, `data.csv`, and runs the exact CLI. Evaluators run:

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```
