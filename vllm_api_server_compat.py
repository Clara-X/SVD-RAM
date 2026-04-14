import os
import runpy


def patch_transformers_tokenizer_compat() -> None:
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        return

    if hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        return

    @property
    def all_special_tokens_extended(self):  # type: ignore[override]
        # vLLM >= 0.11 expects this attribute. Older transformers builds
        # may not expose it on slow tokenizers (e.g., Qwen2Tokenizer).
        return list(getattr(self, "all_special_tokens", []))

    PreTrainedTokenizerBase.all_special_tokens_extended = all_special_tokens_extended


def patch_vllm_nvml_probe_compat() -> None:
    # Default off: this patch can help specific Slurm/NVML layouts but may
    # destabilize others. Enable explicitly with VLLM_PATCH_NVML_INDEX=1.
    if os.environ.get("VLLM_PATCH_NVML_INDEX", "0") != "1":
        return

    # Some Slurm GPU isolation setups let CUDA run normally but break
    # full-node NVML enumeration during vLLM import-time platform probing.
    # We remap NVML indices to CUDA_VISIBLE_DEVICES to avoid probing GPUs
    # outside the allocated set.
    try:
        from vllm.third_party import pynvml
    except Exception:
        return

    orig_get_count = getattr(pynvml, "nvmlDeviceGetCount", None)
    orig_get_handle = getattr(pynvml, "nvmlDeviceGetHandleByIndex", None)
    if orig_get_count is None or orig_get_handle is None:
        return

    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    visible_ids: list[int] = []
    parse_ok = bool(raw_visible)
    if raw_visible:
        for token in raw_visible.split(","):
            token = token.strip()
            if not token:
                continue
            if token.isdigit() or (token.startswith("-") and token[1:].isdigit()):
                visible_ids.append(int(token))
            else:
                parse_ok = False
                visible_ids = []
                break

    if not parse_ok or not visible_ids:
        return

    def _safe_get_count():
        try:
            count = int(orig_get_count())
        except Exception:
            return len(visible_ids)
        return min(count, len(visible_ids))

    def _safe_get_handle_by_index(index: int):
        candidate_indices: list[int] = []
        if 0 <= index < len(visible_ids):
            candidate_indices.append(visible_ids[index])
        candidate_indices.append(index)

        last_error: Exception | None = None
        seen: set[int] = set()
        for candidate in candidate_indices:
            if candidate in seen:
                continue
            seen.add(candidate)
            try:
                return orig_get_handle(candidate)
            except Exception as exc:  # pragma: no cover - best-effort fallback
                last_error = exc
                continue

        if last_error is not None:
            raise last_error
        return orig_get_handle(index)

    pynvml.nvmlDeviceGetCount = _safe_get_count
    pynvml.nvmlDeviceGetHandleByIndex = _safe_get_handle_by_index


if __name__ == "__main__":
    patch_transformers_tokenizer_compat()
    patch_vllm_nvml_probe_compat()
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
