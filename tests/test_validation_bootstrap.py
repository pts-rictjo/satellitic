from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_bootstrap():
    path = Path(__file__).parents[1] / "examples" / "validation" / "_bootstrap.py"
    spec = importlib.util.spec_from_file_location("satellitic_validation_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_activate_satellitic_dir_prefers_source_tree(tmp_path, monkeypatch):
    module = _load_bootstrap()
    root = tmp_path / "checkout"
    package = root / "src" / "satellitic"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# test package\n")
    result = module.activate_satellitic_dir(root)
    assert result == root
    assert str(root / "src") in __import__("sys").path


def test_activate_satellitic_dir_accepts_installed_package_dir(tmp_path):
    module = _load_bootstrap()
    site = tmp_path / "site-packages"
    package = site / "satellitic"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# test package\n")
    result = module.activate_satellitic_dir(package)
    assert result == site
    assert str(site) in __import__("sys").path


def test_default_satellitic_dir_is_independent_of_working_directory():
    module = _load_bootstrap()
    script = Path(__file__).parents[1] / "examples" / "validation" / "run_p676_clear_sky_campaign.py"
    assert module.default_satellitic_dir(script) == Path(__file__).parents[1]
