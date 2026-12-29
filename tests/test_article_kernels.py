"""Проверка, что все Kaggle-ядра воспроизводятся из таблицы генератора."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _package_module():
    path = ROOT / "scripts" / "build_article_package.py"
    spec = importlib.util.spec_from_file_location("build_article_package", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_checked_in_kernels_match_table_generator() -> None:
    module = _package_module()
    specs = module.all_kernel_specs()
    slugs = [item["slug"] for item in specs]
    assert len(slugs) == len(set(slugs))
    assert len(slugs) == 42

    kernels = module.KERNELS_DIR
    actual = {
        path.name
        for path in kernels.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    }
    assert actual == set(slugs)

    for item in specs:
        main_code, metadata = module.render_kernel(item)
        folder = kernels / item["slug"]
        assert (folder / "main.py").read_text(encoding="utf-8") == main_code
        assert (
            folder / "kernel-metadata.json"
        ).read_text(encoding="utf-8") == metadata


def test_build_kernels_regenerates_directory(tmp_path: Path) -> None:
    module = _package_module()
    module.KERNELS_DIR = tmp_path / "kernels"
    module.build_kernels()

    generated = {
        path.name
        for path in module.KERNELS_DIR.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    }
    expected = {item["slug"] for item in module.all_kernel_specs()}
    assert generated == expected
    for slug in expected:
        assert (module.KERNELS_DIR / slug / "main.py").is_file()
        assert (module.KERNELS_DIR / slug / "kernel-metadata.json").is_file()
