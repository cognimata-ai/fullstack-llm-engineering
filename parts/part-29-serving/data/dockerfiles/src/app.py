"""One service, shipped three ways.

Two probes, not one. ``/livez`` answers from the process and touches nothing
else, because a liveness probe that reads a dependency turns that dependency's
outage into a restart loop. ``/readyz`` reads the dependencies and is allowed
to fail -- which is the whole point of having it.
"""

import os
import time
from typing import Any

from fastapi import FastAPI, Response

BOOTED_AT = time.monotonic()

app = FastAPI(title="p29-service", version=os.environ.get("APP_VERSION", "0.0.0"))


def _dependencies() -> dict[str, bool]:
    """Dependency health, faked from the environment so a probe can be exercised.

    ``P29_DOWN`` is a comma-separated list of dependency names to report down.
    """
    down = {n.strip() for n in os.environ.get("P29_DOWN", "").split(",") if n.strip()}
    return {name: name not in down for name in ("store", "model")}


@app.get("/livez")
def livez() -> dict[str, Any]:
    """Is this process running? Nothing else is in scope."""
    return {"status": "ok", "uptime_s": round(time.monotonic() - BOOTED_AT, 4)}


@app.get("/readyz")
def readyz(response: Response) -> dict[str, Any]:
    """Can this process serve a request right now? A 503 is a real answer."""
    deps = _dependencies()
    ok = all(deps.values())
    response.status_code = 200 if ok else 503
    return {
        "status": "ok" if ok else "down",
        "version": app.version,
        "services": {k: ("healthy" if v else "unhealthy") for k, v in deps.items()},
    }


@app.get("/answer")
def answer(q: str = "") -> dict[str, Any]:
    """The work. Deterministic, so a latency sample measures serving and not luck."""
    return {"query": q, "answer": q[::-1], "length": len(q)}
