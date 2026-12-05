import json
import random
import socket
from urllib.error import URLError
from urllib.request import Request, urlopen


def choose_port(requested: int) -> int:
    if requested:
        if requested > 55000:
            raise ValueError(
                "HTTP port must be at most 55000 so all SGLang derived ports are valid"
            )
        return requested
    # SGLang 0.5.x derives a gRPC port as HTTP port + 10000, even when the
    # gRPC mode is disabled.  Do not accept the kernel's unrestricted
    # ephemeral allocation here: it may be above 55535 and make that derived
    # port invalid during argument parsing.
    for _ in range(64):
        port = random.SystemRandom().randint(20000, 55000)
        # Native SGLang derives a gRPC port as HTTP+10000.  DP workers choose
        # their own internal rendezvous ports; do not force one shared address
        # here, because every DP scheduler would bind that same TCPStore.
        required_ports = [port, port + 10_000]
        reservations: list[socket.socket] = []
        try:
            for candidate in required_ports:
                sock = socket.socket()
                sock.bind(("127.0.0.1", candidate))
                reservations.append(sock)
        except OSError:
            pass
        else:
            return port
        finally:
            for sock in reservations:
                sock.close()
    raise RuntimeError("could not reserve a valid local SGLang HTTP port")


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
