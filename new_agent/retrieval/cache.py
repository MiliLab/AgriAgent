def prepare_milvus_cache(home=None):
    import tempfile
    from pathlib import Path

    cache = (Path(home) if home is not None else Path.home()) / ".cache" / "milvus"
    # Native initialization can race when two first-use services create this
    # directory together. Python's exist_ok handles concurrent creation.
    cache.mkdir(parents=True, exist_ok=True)
    # Fail immediately on a node-local permission or filesystem problem.
    with tempfile.TemporaryFile(dir=cache) as probe:
        probe.write(b"cache startup probe")
        probe.flush()
    return cache
