"""Lazy adapter registry. API and pipelines resolve adapters without knowing model names."""
from functools import lru_cache
from importlib import import_module
import sys
from pathlib import Path


def _load(path: str, options: dict | None = None):
    from config import get_settings
    settings = get_settings()
    for model_dir in (settings.deepfake_model_dir, settings.phishing_model_dir):
        parent = str(Path(model_dir).resolve().parent)
        if parent not in sys.path:
            sys.path.append(parent)
    module_name, class_name = path.rsplit(":", 1)
    adapter_class = getattr(import_module(module_name), class_name)
    return adapter_class(**(options or {}))


def _branch_adapter(branch: str, specifications: list[dict], fallback: str):
    if not specifications:
        return _load(fallback)

    from services.model_adapters.ensemble import ModelEnsembleAdapter

    members = []
    for index, specification in enumerate(specifications, start=1):
        if not isinstance(specification, dict):
            raise ValueError(f"{branch.upper()}_MODELS entries must be JSON objects.")
        adapter_path = specification.get("adapter")
        if not isinstance(adapter_path, str) or ":" not in adapter_path:
            raise ValueError(f"{branch.upper()}_MODELS entry {index} needs an adapter='module:Class' value.")
        name = str(specification.get("name") or f"{branch}_model_{index}").strip()
        if not name:
            raise ValueError(f"{branch.upper()}_MODELS entry {index} has an empty name.")
        options = specification.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"{branch.upper()}_MODELS entry {name!r} options must be a JSON object.")
        members.append((name, _load(adapter_path, options)))
    return ModelEnsembleAdapter(branch, members)


@lru_cache(maxsize=1)
def _get_deepfake_branch_adapter():
    from config import get_settings
    settings = get_settings()
    return _branch_adapter("deepfake", settings.deepfake_models, settings.deepfake_adapter)


@lru_cache(maxsize=1)
def get_deepfake_adapter(detector_name: str | None = None):
    """Resolve the configured Deepfake branch or one named detector."""
    from config import get_settings
    settings = get_settings()
    if detector_name is not None:
        # Resolve trial models before constructing the legacy branch. This keeps
        # an unused default model out of memory when a trial is selected.
        for index, specification in enumerate(settings.deepfake_trial_models, start=1):
            if not isinstance(specification, dict):
                raise ValueError(f"DEEPFAKE_TRIAL_MODELS entry {index} must be a JSON object.")
            name = str(specification.get("name") or f"deepfake_trial_{index}").strip()
            if name == detector_name:
                return _get_trial_adapter(name)

        branch = _get_deepfake_branch_adapter()
        for name, adapter in getattr(branch, "members", []):
            if name == detector_name:
                return adapter
        if not settings.deepfake_models and detector_name == settings.active_model:
            return branch
        raise ValueError(f"Unknown Deepfake detector: {detector_name}")

    branch = _get_deepfake_branch_adapter()
    if detector_name is None:
        return branch
    raise ValueError(f"Unknown Deepfake detector: {detector_name}")


@lru_cache(maxsize=1)
def _get_trial_adapter(detector_name: str):
    """Cache only the chosen trial model to bound CPU/GPU memory use."""
    from config import get_settings
    settings = get_settings()
    for index, specification in enumerate(settings.deepfake_trial_models, start=1):
        if not isinstance(specification, dict):
            raise ValueError(f"DEEPFAKE_TRIAL_MODELS entry {index} must be a JSON object.")
        name = str(specification.get("name") or f"deepfake_trial_{index}").strip()
        if name != detector_name:
            continue
        adapter_path = specification.get("adapter")
        if not isinstance(adapter_path, str) or ":" not in adapter_path:
            raise ValueError(f"DEEPFAKE_TRIAL_MODELS entry {name!r} needs adapter='module:Class'.")
        options = specification.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"DEEPFAKE_TRIAL_MODELS entry {name!r} options must be a JSON object.")
        return _load(adapter_path, options)
    raise ValueError(f"Unknown Deepfake trial detector: {detector_name}")


def get_configured_deepfake_detector_names() -> list[str]:
    from config import get_settings
    settings = get_settings()
    names = ([str(item.get("name") or f"deepfake_model_{index}").strip()
              for index, item in enumerate(settings.deepfake_models, start=1)
              if isinstance(item, dict)] if settings.deepfake_models else [])
    for index, item in enumerate(settings.deepfake_trial_models, start=1):
        if isinstance(item, dict):
            name = str(item.get("name") or f"deepfake_trial_{index}").strip()
            if name and name not in names:
                names.append(name)
    if not names:
        names.append(settings.active_model)
    return names


@lru_cache(maxsize=1)
def get_phishing_adapter():
    from services.model_adapters.phishing import PhishingAdapter

    return PhishingAdapter()


def reset_adapters() -> None:
    get_deepfake_adapter.cache_clear()
    _get_trial_adapter.cache_clear()
    _get_deepfake_branch_adapter.cache_clear()
    get_phishing_adapter.cache_clear()
