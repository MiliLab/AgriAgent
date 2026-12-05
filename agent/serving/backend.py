"""Interface for backends that serve the OpenAI chat completions API."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ServerSettings:
    model_path: Path
    model_name: str
    port: int
    context_length: int
    memory_fraction: float
    max_num_seqs: int
    max_images: int


@dataclass(frozen=True)
class ServerLaunch:
    command: list[str]
    environment: dict[str, str]


class ModelServerBackend(Protocol):
    def prepare(self, settings: ServerSettings, run: Path) -> ServerLaunch:
        """Prepare assets and return a foreground command serving on loopback."""
        ...
