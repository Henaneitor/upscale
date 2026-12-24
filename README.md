# Upscale

Enlarges pictures up to 4 times on your own graphics card, with the AI model
[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0).
No picture leaves the computer.

It is a command without a window, `upscale-engine`, made for other programs. The one that
uses it is the edit mode of [Reflet](https://github.com/Henaneitor/reflet), an image viewer.

## What it needs

- Linux on x86_64, with [Nix](https://nixos.org).
- An NVIDIA graphics card, with its driver. It uses more than 10 GB of graphics memory while it
  works, so close games first. Tested on an RTX 5070 Ti with 16 GB, on NixOS.
- About 15 GB of disk: PyTorch and the model.

## Install it

In a NixOS configuration, with this repository as an input (`flake = false`):

```nix
environment.systemPackages = [ (pkgs.callPackage "${upscale}/package.nix" { }) ];
```

It needs `nixpkgs.config.allowUnfree = true`: PyTorch for NVIDIA cards uses CUDA, which is
free of charge but not open source. PyTorch is not compiled: the recipe uses its official binaries.

To build it on its own: `nix build github:Henaneitor/upscale`.

## What it can do

| Setting | Values |
|---|---|
| Size | 1× (same size, more detail), 2×, 4×, or a long side in pixels |
| Creativity | From 0, faithful to the original, to 8, which makes up more texture. 4 is recommended |
| Film grain | Amount and size, added to the result |
| Format | PNG, JPEG or WebP. The original is never replaced |

A 1344 × 756 picture takes about 9 s at 2× and 30 s at 4× on that card.

## How to talk to it

One JSON object per line on standard input, and one per line back. All of it is explained at the
top of [`engine/engine.py`](engine/engine.py).

| File | What is in it |
|---|---|
| `package.nix` | The recipe, with every version pinned |
| `engine/engine.py` | Answers the requests, and starts the model only when it is needed |
| `engine/worker.py` | Runs the model, in its own process |
| `engine/images.py` | Reads and saves pictures |
| `engine/grain.py` | The film grain |

The model leaves the graphics memory after two minutes without work, or as soon as the program that
started the engine ends.

## Where it comes from

- The model and [its code](https://github.com/kandinskylab/kandinsky-image-sr): Kandinsky Lab, MIT
  license. The model includes the VAE of FLUX.1-schnell, by Black Forest Labs, Apache 2.0.
- [PyTorch](https://pytorch.org) and everything else: nixpkgs.
