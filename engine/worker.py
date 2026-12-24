"""The engine: runs Kandinsky ImageSR 2.0 in its own process.

Reads one JSON job per line from standard input and answers with JSON events on
standard output. It ends when its input is closed.
"""

import json
import os
import queue
import sys
import threading
import traceback

events = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)  # Whatever the libraries print goes to the log.

jobs = queue.Queue()
cancelled = set()


class Cancelled(Exception):
    pass


def send(job, event, **values):
    print(json.dumps({"id": job["id"], "event": event, **values}), file=events, flush=True)


def listen():
    for line in sys.stdin:
        message = json.loads(line)
        if "cancel" in message:
            cancelled.add(message["cancel"])
        else:
            jobs.put(message)
    os._exit(0)


def load_model():
    import torch
    from kandinsky_image_sr import KandinskyImageSRPipeline

    if not torch.cuda.is_available():
        raise NoDevice("no NVIDIA graphics card that PyTorch can use")

    pipe = KandinskyImageSRPipeline.from_pretrained(
        os.environ["UPSCALE_MODEL"], dtype=torch.bfloat16
    )
    return pipe.to("cuda")


class NoDevice(Exception):
    pass


def check(job):
    if job["id"] in cancelled:
        raise Cancelled


def process(pipe, job):
    import torch
    from images import read
    from PIL import Image

    source = read(job["input"])
    size = (job["width"], job["height"])
    done = 0
    infer = type(pipe)._infer_tiles

    def infer_and_report(*arguments):
        nonlocal done
        check(job)
        result = infer(pipe, *arguments)
        torch.cuda.synchronize()
        done += 1
        send(job, "progress", done=done, total=job["tiles"])
        return result

    pipe._infer_tiles = infer_and_report
    torch.manual_seed(0)
    with torch.inference_mode():
        result = pipe(
            source.convert("RGB"), upscale_factor=job["factor"], creativity=job["detail"]
        ).images[0]
    check(job)
    send(job, "finishing")
    if result.size != size:
        result = result.resize(size, Image.Resampling.LANCZOS)
    if source.mode == "RGBA":
        result.putalpha(source.getchannel("A").resize(size, Image.Resampling.LANCZOS))
    result.save(job["output"], compress_level=1)
    check(job)


def main():
    threading.Thread(target=listen, daemon=True).start()
    pipe = None
    while True:
        job = jobs.get()
        reply = "done", {}
        try:
            check(job)
            if pipe is None:
                send(job, "loading")
                pipe = load_model()
            check(job)
            send(job, "progress", done=0, total=job["tiles"])
            process(pipe, job)
        except Cancelled:
            reply = "cancelled", {}
        except Exception as error:
            traceback.print_exc()
            kinds = {"OutOfMemoryError": "memory", "NoDevice": "device"}
            reply = "error", {"kind": kinds.get(type(error).__name__, "failed")}
        if pipe is not None:
            import torch

            torch.cuda.empty_cache()  # Keeps only the model in the graphics memory.
        send(job, reply[0], **reply[1])


if __name__ == "__main__":
    main()
