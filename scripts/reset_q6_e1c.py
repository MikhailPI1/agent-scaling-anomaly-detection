"""Удалить и заново создать/запустить ядро article-q6-e1c-balanced."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.article_kaggle as ak


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    slug = "article-q6-e1c-balanced"
    ref = f"{ak.USER}/{slug}"
    try:
        result = api.kernels_delete(ref, no_confirm=True)
        print("deleted", ref, result, flush=True)
    except Exception as exc:  # noqa: BLE001
        print("delete warning:", exc, flush=True)
    time.sleep(3)
    response = api.kernels_push(str(ak.KERNELS / slug), acc="NvidiaTeslaT4")
    error = ak._push_error(response)
    print("push error:", error, flush=True)
    if error:
        raise SystemExit(1)
    print("re-pushed", ref, flush=True)


if __name__ == "__main__":
    main()
