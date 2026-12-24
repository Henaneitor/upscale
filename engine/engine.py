"""The engine for other programs, such as the editing mode of Reflet.

It is one process: one JSON request per line on standard input, one JSON event per line on
standard output, and the log on standard error. It ends, and frees the graphics memory, when its
input is closed. Fields that are not known are ignored.

On start it says what it can do:
    {"event": "ready", "protocol": 1, "extensions": [".png", ...], "defaults": {...}}

Every request has an "id", and ends in exactly one of the events marked with *. Any of them can
end in * {"id": 1, "event": "error", "kind": "...", "reason": "..."}, where kind is "failed",
"memory" (not enough on the graphics card), "device" (no NVIDIA graphics card that it can use),
"unsupported" (it cannot read the picture) or "unneeded" (the picture is already that large).

    {"id": 1, "plan": {"width": 1344, "height": 756, "size": "x2"}}
      * {"event": "plan", "width": 2688, "height": 1512, "capped": false, "seconds": 9}
    size: "x1" (same size, more detail), "x2", "x4" or "custom", with "long_side" in pixels.
    width and height are those of the upright picture. capped: smaller than asked for, because
    the model reaches 4 times.

    {"id": 2, "upscale": {"input": path, "size": "x2", "creativity": 4, "output": path.png}}
        {"event": "loading"}, {"event": "progress", "done": 3, "total": 28}, {"event": "finishing"}
      * {"event": "done", "width": 3840, "height": 2160}
      * {"event": "cancelled"}, after {"cancel": 2}, which has no answer of its own
    creativity: from 0, faithful to the original, to 8, which makes up more texture. Its authors
    recommend 4, and less for small text and details that must stay as they are.
    The output is upright, in sRGB, and keeps the transparency. It only appears when complete.

    {"id": 3, "grain": {"long_side": 3840, "output": path}}
      * {"event": "done", "side": 2048, "sizes": 8}
    The output has the texture of each size, one after another, a byte per pixel. See grain.py.

    {"id": 4, "save": {"result": path, "source": path, "format": "png", "quality": 92,
                       "grain": {"amount": 25, "size": 3, "shift": [x, y]},
                       "folder": null, "target": null}}
      * {"event": "saved", "path": path}
    format: "png", "jpeg" or "webp". Without a target it goes next to the source, or to the
    folder, with a new name that never replaces a file. A target is replaced if it exists, unless
    it is the source, and its extension decides the format. grain is optional.
"""

import errno
import json
import os
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from grain import SIDE, SIZES, add_grain, textures
from images import SUFFIXES, save
from PIL import Image, UnidentifiedImageError

EXTENSIONS = [".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".avif", ".tif", ".tiff", ".bmp"]
DEFAULTS = {
    "size": "x2",
    "long_side": 3840,
    "creativity": 4,
    "grain": {"amount": 0, "size": 3},
    "format": "png",
    "quality": 92,
}
IDLE = 120  # Seconds until the model leaves the graphics memory.
LARGEST = 16384
PACE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "upscale/tile_seconds"

events = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)  # Whatever the libraries print goes to the log.
writing = threading.Lock()


class Refused(Exception):
    def __init__(self, kind, reason=""):
        super().__init__(reason or kind)
        self.kind = kind


def send(event, **values):
    with writing:
        print(json.dumps({**values, "event": event}), file=events, flush=True)


def refuse(number, error):
    kind = error.kind if isinstance(error, Refused) else "failed"
    if kind == "failed":
        traceback.print_exception(error)
    reason = getattr(error, "strerror", None) or str(error)
    send("error", id=number, kind=kind, reason=reason)


def tiles_along(length, factor):
    # The model works on output tiles of 1024 pixels that overlap by a quarter.
    tile = 1024 // factor
    if length <= tile:
        return 1
    step = tile * 3 // 4
    starts = (length - tile + step - 1) // step
    return starts + (1 if (starts - 1) * step + tile < length else 0)


def make_plan(width, height, size, long_side=None):
    """How large the result is and how much work it takes."""
    plan = {"width": width, "height": height, "factor": 1, "capped": False}
    if size != "x1":
        side = max(width, height)
        if size == "custom" and not long_side:
            raise ValueError("custom needs long_side")
        wanted = {"x2": 2, "x4": 4, "custom": (long_side or 0) / side}[size]
        if wanted <= 1:
            raise Refused("unneeded")
        scale = min(wanted, 4, LARGEST / side)
        if scale <= 1:
            raise Refused("unneeded")
        plan["width"] = max(1, int(width * scale + 0.5))
        plan["height"] = max(1, int(height * scale + 0.5))
        plan["factor"] = 2 if scale <= 2 else 4
        plan["capped"] = scale < wanted
    plan["tiles"] = tiles_along(width, plan["factor"]) * tiles_along(height, plan["factor"])
    return plan


def upright_size(path):
    try:
        with Image.open(path) as image:
            if getattr(image, "is_animated", False):
                raise Refused("unsupported", "animated")
            width, height = image.size
            turned = image.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    except (UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise Refused("unsupported", str(error)) from error
    return (height, width) if turned else (width, height)


def tile_seconds():
    try:
        return min(600.0, max(0.01, float(PACE.read_text())))
    except (OSError, ValueError):
        return 1.1


class Model:
    """The process with the model (worker.py): started when needed, stopped when idle."""

    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.jobs = {}
        self.timer = None

    def upscale(self, number, request):
        plan = make_plan(
            *upright_size(request["input"]), request["size"], request.get("long_side")
        )
        output = Path(request["output"])
        partial = output.with_name(f".{output.stem}.{number}.partial.png")
        with self.lock:
            if self.timer:
                self.timer.cancel()
            if self.process is None:
                self.process = subprocess.Popen(
                    [os.environ["UPSCALE_WORKER"]],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                threading.Thread(target=self.listen, args=[self.process], daemon=True).start()
            self.jobs[number] = {"plan": plan, "output": output, "partial": partial}
            self.tell(
                id=number,
                input=str(request["input"]),
                output=str(partial),
                width=plan["width"],
                height=plan["height"],
                factor=plan["factor"],
                detail=request.get("creativity", DEFAULTS["creativity"]),
                tiles=plan["tiles"],
            )

    def tell(self, **message):
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except OSError:
            pass  # It has just ended: listen() answers.

    def cancel(self, number):
        with self.lock:
            if number in self.jobs:
                self.tell(cancel=number)

    def listen(self, process):
        for line in process.stdout:
            message = json.loads(line)
            with self.lock:
                self.handle(message)
        process.wait()
        with self.lock:
            if self.process is process:
                self.process = None
                for number in list(self.jobs):
                    self.finish(number, "error", kind="failed", reason="the model stopped")

    def handle(self, message):
        number, event = message.pop("id"), message.pop("event")
        job = self.jobs.get(number)
        if job is None:
            return
        if event == "progress":
            self.measure(job, message)
        if event == "done":
            try:
                job["partial"].replace(job["output"])
            except OSError as error:
                self.finish(number, "error", kind="failed", reason=error.strerror)
                return
            self.finish(number, "done", width=job["plan"]["width"], height=job["plan"]["height"])
        elif event in ("cancelled", "error"):
            self.finish(number, event, **({"reason": ""} if event == "error" else {}), **message)
        else:
            send(event, id=number, **message)

    def measure(self, job, message):
        now = os.times().elapsed
        if message["done"] == 0:
            job["start"] = now
        elif message["done"] == message["total"] >= 6 and "start" in job:  # Fewer say little.
            try:
                PACE.parent.mkdir(parents=True, exist_ok=True)
                PACE.write_text(str((now - job["start"]) / message["total"]))
            except OSError:
                pass

    def finish(self, number, event, **values):
        self.jobs.pop(number)["partial"].unlink(missing_ok=True)
        if not self.jobs:
            self.timer = threading.Timer(IDLE, self.rest)
            self.timer.daemon = True
            self.timer.start()
        send(event, id=number, **values)

    def rest(self):
        with self.lock:
            if self.process and not self.jobs:
                self.process.stdin.close()
                self.process = None


def plan(request):
    plan = make_plan(
        request["width"], request["height"], request["size"], request.get("long_side")
    )
    seconds = round(plan["tiles"] * tile_seconds())
    return "plan", {key: plan[key] for key in ("width", "height", "capped")} | {"seconds": seconds}


def prepare_grain(request):
    output = Path(request["output"])
    partial = output.with_name(output.name + ".partial")
    try:
        with open(partial, "wb") as file:
            for texture in textures(request["long_side"]):
                file.write(texture.tobytes())
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return "done", {"side": SIDE, "sizes": len(SIZES)}


def store(request):
    source = Path(request["source"])
    grain = request.get("grain") or {"amount": 0}
    kind = request["format"]
    target = Path(request["target"]) if request.get("target") else None
    if target:
        # The name that was typed says the format; without one, it gets that of the format.
        kinds = {suffix: name for name, suffix in SUFFIXES.items()} | {".jpeg": "jpeg"}
        if target.suffix.lower() in kinds:
            kind = kinds[target.suffix.lower()]
        else:
            target = target.with_name(target.name + SUFFIXES[kind])
            if target.exists():
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST))
        if target.exists() and source.exists() and target.samefile(source):
            raise Refused("failed", "the original is never replaced")

    def finish(image):
        if not grain["amount"]:
            return image
        pixels = np.asarray(image)
        return Image.fromarray(add_grain(pixels, grain["amount"], grain["size"], grain["shift"]))

    path = save(
        Path(request["result"]),
        Path(request.get("folder") or source.parent),
        source.stem,
        kind,
        request.get("quality", DEFAULTS["quality"]),
        target,
        finish,
    )
    return "saved", {"path": str(path)}


def answer(number, action, request):
    try:
        event, values = action(request)
    except Exception as error:
        refuse(number, error)
    else:
        send(event, id=number, **values)


def main():
    model = Model()
    pool = ThreadPoolExecutor(1)  # Saving and preparing grain, one at a time.
    send("ready", protocol=1, extensions=EXTENSIONS, defaults=DEFAULTS)
    for line in sys.stdin:
        try:
            message = json.loads(line)
            if "cancel" in message:
                model.cancel(message["cancel"])
                continue
            number = message["id"]
        except (ValueError, KeyError, TypeError) as error:
            print(f"not a request: {error!r}", file=sys.stderr, flush=True)
            continue
        if "plan" in message:
            answer(number, plan, message["plan"])
        elif "upscale" in message:
            try:
                model.upscale(number, message["upscale"])
            except Exception as error:
                refuse(number, error)
        elif "grain" in message:
            pool.submit(answer, number, prepare_grain, message["grain"])
        elif "save" in message:
            pool.submit(answer, number, store, message["save"])
        else:
            refuse(number, Refused("unsupported", "not a known request"))
    pool.shutdown()  # What was being saved is saved.
    os._exit(0)  # The model ends too: its input closes.


if __name__ == "__main__":
    main()
