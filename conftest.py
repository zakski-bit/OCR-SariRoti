import os
import shutil

from fastapi.staticfiles import StaticFiles

import database
import report_exporter
import self_learning_dataset
import server_api

collect_ignore = [
    os.path.join(os.path.dirname(__file__), "_backup_pre_patch"),
]

# ponytail: pytest must never touch live data. Test runs previously wrote straight into
# the real retur_database.db, audit_trail.jsonl, assets/uploads, assets/crops,
# assets/reports and dataset/self_learning — wiping seeded/uploaded docs and leaking
# TEST_ISOLATION rows into the self-learning dataset. All five write targets are
# resolved at call time from module globals, so plain attribute patches redirect every
# runtime write into .pytest_runtime/ (rebuilt fresh each session, removed at the end).
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_RUNTIME_DIR = os.path.join(_PROJECT_DIR, ".pytest_runtime")
_SKIP_ASSET_ENTRIES = {"crops", "uploads", "reports"}
_PATCHED = {}


def _build_runtime_dir():
    shutil.rmtree(_RUNTIME_DIR, ignore_errors=True)
    os.makedirs(os.path.join(_RUNTIME_DIR, "assets", "uploads"))
    os.makedirs(os.path.join(_RUNTIME_DIR, "assets", "crops"))
    os.makedirs(os.path.join(_RUNTIME_DIR, "assets", "reports"))
    for entry in os.listdir(os.path.join(_PROJECT_DIR, "assets")):
        if entry in _SKIP_ASSET_ENTRIES:
            continue
        src = os.path.join(_PROJECT_DIR, "assets", entry)
        dst = os.path.join(_RUNTIME_DIR, "assets", entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    for entry in ("self_learning", "curriculum_burik"):
        shutil.copytree(
            os.path.join(_PROJECT_DIR, "dataset", entry),
            os.path.join(_RUNTIME_DIR, "dataset", entry),
        )
    shutil.copy2(
        os.path.join(_PROJECT_DIR, "index.html"),
        os.path.join(_RUNTIME_DIR, "index.html"),
    )


def pytest_configure(config):
    _build_runtime_dir()
    _PATCHED.update(
        db_path=database.DEFAULT_DB_PATH,
        base_dir=server_api.BASE_DIR,
        audit_log=server_api.AUDIT_LOG_FILE,
        dataset_dir=self_learning_dataset.DEFAULT_DATASET_DIR,
        htr_digits_dir=self_learning_dataset.HTR_DIGITS_DIR,
        htr_lines_dir=self_learning_dataset.HTR_LINES_DIR,
        reports_dir=report_exporter.REPORTS_DIR,
    )
    database.DEFAULT_DB_PATH = os.path.join(_RUNTIME_DIR, "retur_database.db")
    server_api.BASE_DIR = _RUNTIME_DIR
    server_api.AUDIT_LOG_FILE = os.path.join(_RUNTIME_DIR, "audit_trail.jsonl")
    self_learning_dataset.DEFAULT_DATASET_DIR = os.path.join(
        _RUNTIME_DIR, "dataset", "self_learning"
    )
    self_learning_dataset.HTR_DIGITS_DIR = os.path.join(
        _RUNTIME_DIR, "dataset", "handwritten_digits"
    )
    self_learning_dataset.HTR_LINES_DIR = os.path.join(
        _RUNTIME_DIR, "dataset", "handwritten_lines"
    )
    report_exporter.REPORTS_DIR = os.path.join(_RUNTIME_DIR, "assets", "reports")
    # ponytail: the /assets and /dataset/self_learning StaticFiles mounts were bound to
    # the real dirs at import time; re-bind them so sample image URLs resolve inside
    # the sandbox too.
    for route in server_api.app.routes:
        route_path = getattr(route, "path", None)
        if route_path == "/assets" and hasattr(route, "app"):
            route.app = StaticFiles(directory=os.path.join(_RUNTIME_DIR, "assets"))
        elif route_path == "/dataset/self_learning" and hasattr(route, "app"):
            route.app = StaticFiles(
                directory=os.path.join(_RUNTIME_DIR, "dataset", "self_learning")
            )
    # ponytail: reset-defaults deliberately clears the DB (no dummy data), but several
    # tests assume seeded sample docs (doc1/doc2/doc3) exist. Seed them once per test
    # session; reset-defaults inside a test will still clear them, which is the point.
    database.init_db()
    server_api.seed_default_documents(force=True)


def pytest_unconfigure(config):
    database.DEFAULT_DB_PATH = _PATCHED["db_path"]
    server_api.BASE_DIR = _PATCHED["base_dir"]
    server_api.AUDIT_LOG_FILE = _PATCHED["audit_log"]
    self_learning_dataset.DEFAULT_DATASET_DIR = _PATCHED["dataset_dir"]
    self_learning_dataset.HTR_DIGITS_DIR = _PATCHED["htr_digits_dir"]
    self_learning_dataset.HTR_LINES_DIR = _PATCHED["htr_lines_dir"]
    report_exporter.REPORTS_DIR = _PATCHED["reports_dir"]
    shutil.rmtree(_RUNTIME_DIR, ignore_errors=True)
