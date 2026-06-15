import os

import uvicorn


if __name__ == "__main__":
    port = int(os.environ.get("BACKEND_PORT", "8001"))
    # reload reloads workers on every file change (incl. written artifacts) and
    # is dev-only. Off by default; set BACKEND_RELOAD=1 for local development.
    reload = os.environ.get("BACKEND_RELOAD", "0") == "1"
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=reload)
