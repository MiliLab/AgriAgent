"""Prepare assets and the command for the bundled vLLM backend."""

import json
import os
import sys
from pathlib import Path

from .backend import ServerLaunch, ServerSettings


def prepare_compatible_model(source, destination):
    """Translate Transformers 5 tokenizer metadata for Transformers 4 readers.

    Model weights, vocabulary, token IDs and image preprocessing stay unchanged.
    All large assets are linked to the original, checksum-verified bundle.
    """
    source, destination = Path(source).resolve(), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    changes = []
    for original in source.iterdir():
        target = destination / original.name
        if original.name == "tokenizer_config.json":
            config = json.loads(original.read_text())
            extra = config.get("extra_special_tokens")
            if isinstance(extra, list):
                config.pop("extra_special_tokens")
                config["additional_special_tokens"] = list(
                    dict.fromkeys(config.get("additional_special_tokens", []) + extra)
                )
                changes.append(
                    "extra_special_tokens list -> additional_special_tokens list"
                )
            target.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        else:
            target.symlink_to(original, target_is_directory=original.is_dir())
    (destination.parent / "compatibility.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "compatible_model": str(destination),
                "metadata_changes": changes,
                "weights_modified": False,
                "vocabulary_modified": False,
            },
            indent=2,
        )
        + "\n"
    )
    return destination


class VLLMBackend:
    def prepare(self, settings: ServerSettings, run: Path) -> ServerLaunch:
        compatible_model = prepare_compatible_model(
            settings.model_path, run / "compatible_model"
        )
        environment = dict(os.environ)
        headers = (
            Path(sys.prefix)
            / "include"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
        )
        if (headers / "Python.h").is_file():
            environment["CPATH"] = str(headers) + os.pathsep + environment.get("CPATH", "")
        cuda_link = Path(sys.prefix) / "lib/cuda-link"
        if (cuda_link / "libcuda.so").is_file():
            environment.setdefault("TRITON_LIBCUDA_PATH", str(cuda_link))
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(compatible_model),
            "--served-model-name",
            settings.model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(settings.port),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            str(settings.context_length),
            "--gpu-memory-utilization",
            str(settings.memory_fraction),
            "--max-num-seqs",
            str(settings.max_num_seqs),
            "--max-num-batched-tokens",
            "8192",
            "--enforce-eager",
            "--skip-mm-profiling",
            "--limit-mm-per-prompt",
            json.dumps({"image": settings.max_images, "video": 0}),
        ]
        return ServerLaunch(command, environment)
