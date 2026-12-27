"""Оркестратор validation-тюнинга CCM-TAD (Q7)."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.article_kaggle as ak
from experiments.article import analyze_ccm_tuning

SLUG = "article-q7-ccm-tune"
TARGET = ak.OUTPUTS / SLUG
MERGED = ak.RESULTS / "q7_ccm_tuning" / "metrics_all.json"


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


def metrics_ready() -> bool:
    return bool(list(TARGET.rglob("metrics.json")))


def push_with_retry(api, slug: str) -> None:
    folder = ak.KERNELS / slug
    while True:
        try:
            response = api.kernels_push(str(folder), acc="NvidiaTeslaT4")
        except Exception as exc:  # noqa: BLE001
            log(f"push exception: {exc}")
            time.sleep(60)
            continue
        error = ak._push_error(response)
        if not error:
            log(f"pushed {slug}")
            return
        log(f"push rejected: {error[:160]}")
        if "Maximum batch GPU session count" in error:
            time.sleep(60)
            continue
        raise RuntimeError(f"Kaggle rejected {slug}: {error}")


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True, exist_ok=True)
    push_with_retry(api, SLUG)
    launched_at = time.time()
    seen_active = False
    while True:
        status = status_of(api, SLUG)
        if any(tag in status for tag in ("RUNNING", "QUEUED")):
            seen_active = True
        log(f"status={status[:120]}")
        if "COMPLETE" in status and (seen_active or time.time() - launched_at > 900):
            if not metrics_ready():
                try:
                    api.kernels_output(
                        f"{ak.USER}/{SLUG}", path=str(TARGET), force=True, quiet=True
                    )
                except Exception as exc:  # noqa: BLE001
                    log(f"download failed: {exc}")
            if metrics_ready():
                break
        elif "ERROR" in status or "CANCEL" in status:
            raise RuntimeError(f"{SLUG} failed: {status}")
        time.sleep(60)
    found = list(TARGET.rglob("metrics.json"))
    log(f"metrics found: {found}")
    payload = json.loads(found[0].read_text(encoding="utf-8"))
    MERGED.parent.mkdir(parents=True, exist_ok=True)
    MERGED.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"copied metrics -> {MERGED} ({len(payload.get('results', []))} rows)")
    analyze_ccm_tuning.main()
    log("done")


if __name__ == "__main__":
    main()
