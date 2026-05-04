"""AstraCart AI — convenience launcher.

  python run.py generate     # only (re)generate the CSV dataset
  python run.py initdb       # initialize / reload SQLite
  python run.py backend      # start FastAPI (AstraCart AI backend)
  python run.py frontend     # start Gradio frontend
  python run.py all          # backend + frontend in one process
"""
from __future__ import annotations

import sys
import threading
import time

import uvicorn

from backend.config import settings


def cmd_generate() -> None:
    from data.generate_dataset import generate_csv

    generate_csv()


def cmd_initdb() -> None:
    from backend import database as db

    db.init_db(force_reload=True)
    print(f"Loaded {len(db.get_all_products())} products into {settings.DB_PATH}")


def cmd_backend() -> None:
    uvicorn.run(
        "backend.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=False,
    )


def cmd_frontend() -> None:
    import frontend

    frontend.demo.launch(
        server_name=settings.FRONTEND_HOST,
        server_port=settings.FRONTEND_PORT,
        quiet=True,
        css=frontend.CUSTOM_CSS,
        theme=frontend.THEME,
    )


def cmd_all() -> None:
    t = threading.Thread(target=cmd_backend, daemon=True)
    t.start()
    time.sleep(2)  # give uvicorn a moment to bind
    cmd_frontend()


COMMANDS = {
    "generate": cmd_generate,
    "initdb": cmd_initdb,
    "backend": cmd_backend,
    "frontend": cmd_frontend,
    "all": cmd_all,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    COMMANDS[sys.argv[1]]()
