"""Utility functions for configuration, hashing, RNG helpers, and I/O."""

import yaml
import hashlib
import json
import os
import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime


# ------------------------------------------------------------------
# Path resolution – single source of truth
# ------------------------------------------------------------------

def project_root() -> Path:
    """Return the project root directory (parent of src/)."""
    return Path(__file__).resolve().parent.parent


def resolve_out_dir(path_str: str) -> Path:
    """Resolve an output directory relative to the project root.

    If *path_str* is already absolute it is returned as-is; otherwise it
    is joined to :func:`project_root`.
    """
    p = Path(path_str)
    return p if p.is_absolute() else (project_root() / p)


def resolve_results_dir() -> Path:
    """Return ``<project_root>/results``."""
    return project_root() / "results"


def load_config(path):
    """Load a YAML configuration file and return as dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def config_hash(config):
    """Compute a deterministic short hash of the configuration dict."""
    filtered = {k: v for k, v in config.items() if not k.startswith("_")}
    config_str = json.dumps(filtered, sort_keys=True, default=str)
    return hashlib.sha256(config_str.encode()).hexdigest()[:12]


def get_git_hash():
    """Return the current short git commit hash, or 'N/A'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "N/A"


def make_run_id(method, config):
    """Generate a unique run identifier string."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ch = config_hash(config)
    return f"{method}_{ch}_{ts}"


def ensure_dir(path):
    """Create directory (and parents) if it does not exist; return path."""
    os.makedirs(path, exist_ok=True)
    return path


def truncated_normal(rng, mean, std, low=0.0, high=None):
    """Sample a single value from a truncated normal distribution."""
    if std <= 0:
        return max(mean, low)
    if high is None:
        high = mean + 4 * std
    for _ in range(1000):
        val = rng.normal(mean, std)
        if low <= val <= high:
            return val
    return max(mean, low)


def set_nested(d, key_path, value):
    """Set a nested dict value using a dot-separated key path."""
    keys = key_path.split(".")
    current = d
    for k in keys[:-1]:
        current = current[k]
    # Convert type if the existing value is numeric
    existing = current.get(keys[-1])
    if isinstance(existing, int) and isinstance(value, float) and value == int(value):
        value = int(value)
    current[keys[-1]] = value


def deep_copy_config(config):
    """Deep copy a config dict via JSON round-trip (handles YAML types)."""
    return json.loads(json.dumps(config, default=str))
