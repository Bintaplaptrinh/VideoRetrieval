import os

import uvicorn


if __name__ == "__main__":
    port = int(os.environ.get("BACKEND_PORT", "8001"))
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)
