import json
import socket
from urllib.error import URLError
from urllib.request import Request, urlopen


def choose_port(requested: int) -> int:
    if not 0 <= requested <= 65535:
        raise ValueError("HTTP port must be between 0 and 65535")
    if requested:
        return requested
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def healthy(base: str, model: str) -> dict[str, object] | None:
    # Metadata endpoints may answer before warmup and chat initialization finish.
    # Require generation to succeed before exposing this service to evaluation.
    try:
        request = Request(
            base + "/v1/chat/completions",
            data=json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "temperature": 0,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=15) as response:
            return {
                "endpoint": "/v1/chat/completions",
                "status": response.status,
                "body": response.read(2048).decode("utf-8", "replace"),
            }
    except (URLError, OSError):
        return None
