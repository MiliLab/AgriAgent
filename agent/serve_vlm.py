"""Run a single-GPU CUDA 12 compatible vLLM service with owned lifecycle."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .server_health import choose_port, healthy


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--served-model-name", default="agri-epoch6")
    parser.add_argument("--context-length", type=int, default=65536)
    parser.add_argument("--health-timeout", type=int, default=900)
    parser.add_argument(
        "--max-images",
        type=int,
        default=7,
        help="Query image plus up to six reference photos",
    )
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    args = parser.parse_args()
    run = Path(args.run_dir)
    (run / "logs").mkdir(parents=True, exist_ok=True)
    compatible_model = prepare_compatible_model(
        args.model_path, run / "compatible_model"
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
    port = choose_port(args.port)
    base = f"http://127.0.0.1:{port}"
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(compatible_model),
        "--served-model-name",
        args.served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(args.context_length),
        "--gpu-memory-utilization",
        str(args.memory_fraction),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        "8192",
        "--enforce-eager",
        "--skip-mm-profiling",
        "--limit-mm-per-prompt",
        json.dumps({"image": args.max_images, "video": 0}),
    ]
    (run / "service_config.json").write_text(
        json.dumps(
            {
                "backend": "vllm",
                "command": command,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "api_base": base + "/v1",
            },
            indent=2,
        )
        + "\n"
    )
    process = None

    def terminate(signum, frame):
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        with (
            (run / "logs/vllm.stdout.log").open("a") as stdout,
            (run / "logs/vllm.stderr.log").open("a") as stderr,
        ):
            process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                env=environment,
            )
        (run / "service.pid").write_text(str(process.pid) + "\n")
        deadline = time.monotonic() + args.health_timeout
        report = None
        while time.monotonic() < deadline and process.poll() is None:
            report = healthy(base, args.served_model_name)
            if report:
                break
            time.sleep(2)
        if not report:
            (run / "service_status.json").write_text(
                json.dumps({"state": "startup_failed", "returncode": process.poll()})
                + "\n"
            )
            raise RuntimeError("vLLM startup failed; inspect service logs")
        report.update(
            state="healthy", backend="vllm", pid=process.pid, api_base=base + "/v1"
        )
        (run / "service_status.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"pid": process.pid, "api_base": base + "/v1"}), flush=True)
        code = process.wait()
        if code:
            raise RuntimeError(f"vLLM exited with status {code}")
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        (run / "service_exit.json").write_text(
            json.dumps(
                {
                    "returncode": process.poll() if process is not None else None,
                    "terminated_at": time.time(),
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
