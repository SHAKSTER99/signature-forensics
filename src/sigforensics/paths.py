"""Locations of bundled fixtures, caches, and the web assets."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    env = os.environ.get("SIGFORENSICS_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for candidate in [here.parents[2], Path.cwd()]:
        if (candidate / "data" / "bundled").is_dir() and (candidate / "public").is_dir():
            return candidate
    return here.parents[2]


def bundled_dir() -> Path:
    return project_root() / "data" / "bundled"


def cache_dir() -> Path:
    env = os.environ.get("SIGFORENSICS_CACHE")
    if env:
        return Path(env).resolve()
    return project_root() / "data" / "cache"


def weights_dir() -> Path:
    env = os.environ.get("SIGFORENSICS_WEIGHTS")
    if env:
        return Path(env).resolve()
    return cache_dir() / "weights"


def public_dir() -> Path:
    return project_root() / "public"
