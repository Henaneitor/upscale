# The upscaling engine: `upscale-engine`, used by the edit mode of Reflet.
#
# Everything it needs is here with its version pinned: the code of Kandinsky Lab, the model
# and, from nixpkgs, the official PyTorch build for NVIDIA cards.
{
  lib,
  python3,
  fetchFromGitHub,
  fetchurl,
  linkFarm,
  runCommand,
  stdenv,
  autoPatchelfHook,
  makeWrapper,
  unzip,
}:

let
  # Joins several machines, which is not needed here, but PyTorch does not start without it.
  # This is the binary NVIDIA publishes, in the version PyTorch asks for: nixpkgs compiles it
  # from source, and that takes very long.
  nvshmem = stdenv.mkDerivation {
    pname = "nvshmem-host";
    version = "3.7.2";
    src = fetchurl {
      url = "https://files.pythonhosted.org/packages/4f/4a/037dfbbafc96ad1828ef62326f27970cae2c0eb271cf5b8e6922f32a7427/nvidia_nvshmem_cu13-3.7.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl";
      hash = "sha256-uaT4Q8YrXd7YrTP9bSIOAH3NOfBs7lSSkvW6FM5MI1w=";
    };
    nativeBuildInputs = [ autoPatchelfHook unzip ];
    buildInputs = [ stdenv.cc.cc.lib ];
    unpackCmd = "unzip -q $curSrc -d source";
    installPhase = ''
      install -Dt $out/lib nvidia/nvshmem/lib/libnvshmem_host.so.3
    '';
    meta.license = lib.licenses.unfreeRedistributable;
  };

  python = python3.override {
    self = python;
    packageOverrides = final: prev: {
      # The binaries PyTorch publishes. Without them, it takes hours to compile.
      torch = final.torch-bin;
      torchvision = final.torchvision-bin;
      torch-bin = prev.torch-bin.overridePythonAttrs (old: {
        buildInputs = lib.filter (input: lib.getName input != "libnvshmem") old.buildInputs ++ [
          nvshmem
        ];
        # The binaries call themselves 2.15.0+cu132 (their CUDA version) and nixpkgs just 2.15.0,
        # so its check for matching versions fails. Remove it here and below once nixpkgs fixes it.
        dontCheckPythonMetadata = true;
      });
      torchvision-bin = prev.torchvision-bin.overridePythonAttrs {
        dontCheckPythonMetadata = true;
      };

      kandinsky-image-sr = final.buildPythonPackage {
        pname = "kandinsky-image-sr";
        version = "1.2.0";
        pyproject = true;
        src = fetchFromGitHub {
          owner = "kandinskylab";
          repo = "kandinsky-image-sr";
          rev = "f8119222e190be41486adda7c5153751c198ff39";
          hash = "sha256-jsMtFW8YNqHcm9Dihaz/YmUO/LGbXm2chDJ7VjBn7yw=";
        };
        build-system = [ final.hatchling ];
        # It asks for an older one, but only diffusers uses it.
        pythonRelaxDeps = [ "huggingface-hub" ];
        dependencies = with final; [
          accelerate
          click
          diffusers
          huggingface-hub
          loguru
          numpy
          omegaconf
          pillow
          pydantic
          safetensors
          torch
          transformers
        ];
        pythonImportsCheck = [ "kandinsky_image_sr" ];
        meta = {
          description = "Diffusers pipeline for Kandinsky Image Super-Resolution 2.0";
          homepage = "https://github.com/kandinskylab/kandinsky-image-sr";
          license = lib.licenses.mit;
        };
      };
    };
  };

  # https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0 (MIT), 8 GB.
  model = linkFarm "kandinsky-image-sr-2.0" (
    lib.mapAttrs
      (
        path: hash:
        fetchurl {
          url = "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/44f95143faaac940723baba66e82ad01e8f0cba7/${path}";
          inherit hash;
        }
      )
      {
        "model_index.json" = "sha256-MLDwxYIJNWgLJDs7HjiMxX2wbyz6LUHwkevLmbKburc=";
        "transformer/config.json" = "sha256-bqk98aniJ5yoWIYrvhsDscP6RWjBwmlhAiAFsLVQv58=";
        "transformer/diffusion_pytorch_model.safetensors" = "sha256-7AT41Faxl7sCgdDqe7Jj8JbUujiZIz+lwv+KzuqHlq8=";
        "vae/config.json" = "sha256-031wgUim1j8ACA8umrZ5BN6KUst1smAbHKnb02dIUKE=";
        "vae/diffusion_pytorch_model.safetensors" = "sha256-9bWaJoUVUbZ64f5Y0y52SG4egS3vRpakvql/FmBNQKM=";
      }
  );

  # Two processes: a light one that reads and saves pictures, and the one with the model,
  # which only runs while there is something to upscale.
  light = python3.withPackages (packages: [ packages.numpy packages.pillow ]);
  heavy = python.withPackages (packages: [ packages.kandinsky-image-sr ]);
in
runCommand "upscale-engine-1.0.0"
  {
    pname = "upscale-engine";
    version = "1.0.0";
    nativeBuildInputs = [ makeWrapper ];
    passthru = { inherit model python; };
    meta = {
      description = "Upscale pictures on this computer with Kandinsky ImageSR 2.0";
      mainProgram = "upscale-engine";
      platforms = [ "x86_64-linux" ];
    };
  }
  ''
    mkdir -p $out/share/upscale-engine
    cp ${./engine}/*.py $out/share/upscale-engine
    makeWrapper ${heavy}/bin/python3 $out/libexec/upscale-worker \
      --add-flags $out/share/upscale-engine/worker.py \
      --set UPSCALE_MODEL ${model} \
      --set HF_HUB_OFFLINE 1 \
      --unset PYTHONPATH --unset PYTHONHOME
    makeWrapper ${light}/bin/python3 $out/bin/upscale-engine \
      --add-flags $out/share/upscale-engine/engine.py \
      --set UPSCALE_WORKER $out/libexec/upscale-worker \
      --unset PYTHONPATH --unset PYTHONHOME
  ''
