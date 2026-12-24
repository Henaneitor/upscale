{
  description = "Upscale: enlarge pictures on this computer with Kandinsky ImageSR 2.0";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      # PyTorch for NVIDIA cards includes CUDA, which is free to use but not open source.
      pkgs = import nixpkgs { system = "x86_64-linux"; config.allowUnfree = true; };
    in
    {
      packages.x86_64-linux.default = pkgs.callPackage ./package.nix { };
    };
}
