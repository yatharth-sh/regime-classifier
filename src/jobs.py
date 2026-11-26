"""Runs model training in a background thread so the website stays responsive.
The Train page starts a job and then polls status() every second to show the log."""
import threading
import time

from .pipeline import train_all

_lock = threading.Lock()
_state = {"state": "idle", "log": [], "error": None, "started": None, "finished": None}


def _log(msg):
    stamp = time.strftime("%H:%M:%S")
    with _lock:
        _state["log"].append(f"[{stamp}] {msg}")
    print(msg)


def _worker(quick, refresh):
    try:
        train_all(quick=quick, refresh=refresh, log=_log)
        with _lock:
            _state["state"] = "done"
    except Exception as e:                       # e.g. no internet while downloading
        _log(f"ERROR: {e}")
        with _lock:
            _state["state"] = "error"
            _state["error"] = str(e)
    finally:
        with _lock:
            _state["finished"] = time.time()


def start(quick=True, refresh=False):
    """Start training. Returns False if a job is already running."""
    with _lock:
        if _state["state"] == "running":
            return False
        _state.update(state="running", log=[], error=None, started=time.time(), finished=None)
    threading.Thread(target=_worker, args=(quick, refresh), daemon=True).start()
    return True


def status():
    with _lock:
        return dict(_state, log=list(_state["log"]))
