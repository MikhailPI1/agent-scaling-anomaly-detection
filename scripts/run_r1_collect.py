"""Дожидается оставшихся R1-ядер, скачивает результаты, сливает и анализирует."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.article_kaggle as ak
from scripts.run_r1_pipeline import merge_and_analyze

OUTPUTS = ak.OUTPUTS
SLUGS = ak.R1_CELL_SLUGS


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def status_of(api, slug: str) -> str:
    try:
        response = api.kernels_status(f"{ak.USER}/{slug}")
        if hasattr(response, "get"):
            return str(response.get("status", "UNKNOWN"))
        return str(getattr(response, "status", "UNKNOWN"))
    except Exception as exc:  # noqa: BLE001
        return f"ERR:{exc}"


def metrics_ready(slug: str) -> bool:
    return bool(list((OUTPUTS / slug).rglob("metrics.json")))


def download(api, slug: str) -> bool:
    target = OUTPUTS / slug
    target.mkdir(parents=True, exist_ok=True)
    try:
        api.kernels_output(f"{ak.USER}/{slug}", path=str(target), force=True, quiet=True)
        log(f"downloaded {slug}")
        return metrics_ready(slug)
    except Exception as exc:  # noqa: BLE001
        log(f"download failed {slug}: {exc}")
        return False


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    done = {slug for slug in SLUGS.values() if metrics_ready(slug)}
    log(f"already local: {sorted(done)}")
    while len(done) < len(SLUGS):
        for slug in SLUGS.values():
            if slug in done:
                continue
            status = status_of(api, slug)
            log(f"{slug}: {status[:100]}")
            if "COMPLETE" in status:
                if download(api, slug):
                    done.add(slug)
            elif any(tag in status for tag in ("ERROR", "CANCEL")):
                log(f"failed {slug}: {status[:200]}")
        if len(done) < len(SLUGS):
            time.sleep(60)
    log("all local, merging and analyzing")
    merge_and_analyze()


if __name__ == "__main__":
    main()
