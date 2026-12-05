"""Runs Strata's calibration (tools/calibrate.py) for the plugin's Tuning tab.

The plugin writes this file into its run folder and starts it with the runtime's
Python (PYTHONPATH has the runtime's strata folder). It reads the engine config
the plugin wrote, measures, and writes the progress and the result as JSON next
to it. SIGTERM cancels the measurement. Strata's sources are not changed.

usage: pom_strata_tune.py <config.json> <progress.json> <result.json>
"""
import json
import os
import signal
import sys
import threading
import time
import traceback

config_path, progress_path, result_path = sys.argv[1:4]


def write(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle)
    os.replace(tmp, path)


cancel = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: cancel.set())
started = time.time()
lines = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    lines.append(line)
    del lines[:-40]


def progress(stage, completed, total):
    write(progress_path, {"stage": stage, "completed": completed, "total": total,
                          "started": started, "lines": lines[-12:]})


try:
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        candidate = os.path.join(entry, "tools")
        if os.path.isfile(os.path.join(candidate, "calibrate.py")):
            sys.path.insert(0, candidate)
            break
    import calibrate

    with open(config_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    progress("loading", 0, 1)
    result = calibrate.run(cfg, say=say, progress=progress, cancel_event=cancel)
    write(result_path, {"ok": True, "settings": result.get("settings") or {},
                        "env": result.get("env") or {}, "report": result.get("report") or {},
                        "seconds": round(time.time() - started)})
except BaseException as error:  # noqa: BLE001 - every end is reported to the plugin
    cancelled = cancel.is_set()
    reason = (str(error).splitlines() or [type(error).__name__])[0]
    say("calibration " + ("cancelled" if cancelled else "failed") + ": " + reason)
    if not cancelled:
        traceback.print_exc()
    write(result_path, {"ok": False, "cancelled": cancelled,
                        "error": (str(error).splitlines() or [type(error).__name__])[0],
                        "seconds": round(time.time() - started)})
    sys.exit(1)
