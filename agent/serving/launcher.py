"""Configure and supervise the local model server."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from .backend import ModelServerBackend, ServerSettings
from .health import choose_port, healthy
from .vllm import VLLMBackend

BACKENDS: dict[str, ModelServerBackend] = {"vllm": VLLMBackend()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="vllm")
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
    port = choose_port(args.port)
    base = f"http://127.0.0.1:{port}"
    launch = BACKENDS[args.backend].prepare(
        ServerSettings(
            model_path=Path(args.model_path),
            model_name=args.served_model_name,
            port=port,
            context_length=args.context_length,
            memory_fraction=args.memory_fraction,
            max_num_seqs=args.max_num_seqs,
            max_images=args.max_images,
        ),
        run,
    )
    (run / "service_config.json").write_text(
        json.dumps(
            {
                "backend": args.backend,
                "command": launch.command,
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
            (run / f"logs/{args.backend}.stdout.log").open("a") as stdout,
            (run / f"logs/{args.backend}.stderr.log").open("a") as stderr,
        ):
            process = subprocess.Popen(
                launch.command,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                env=launch.environment,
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
            raise RuntimeError(f"{args.backend} startup failed; inspect service logs")
        report.update(
            state="healthy", backend=args.backend, pid=process.pid, api_base=base + "/v1"
        )
        (run / "service_status.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"pid": process.pid, "api_base": base + "/v1"}), flush=True)
        code = process.wait()
        if code:
            raise RuntimeError(f"{args.backend} exited with status {code}")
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
