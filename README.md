# JupyterHub with GPU-accelerated PyTorch on BC-250

- Serve **GPU-accelerated PyTorch notebooks** from an AsRock **BC-250**
  mining board: JupyterHub on a single-node Kubernetes (k3s) cluster on the
  same machine, one GPU-enabled pod and persistent disk per user.
- The GPU is handed to **unprivileged** pods by a device plugin.
- **Tailnet-only.** Access and HTTPS are handled by **Tailscale** as an
  in-pod sidecar. There is no LAN front door: no Ingress, no ingress
  controller, and the Hub's proxy binds loopback only.
- **Learn Kubernetes along the way.** This repo contains a walkthrough
  plus every manifest, Dockerfile, and helper script. It is explicitly for
  learning, **not a production reference**.

This repo is only the Kubernetes / JupyterHub half of the project:
- [pytorch-gpu-bc250](https://github.com/mxreyer/pytorch-gpu-bc250) describes how to get PyTorch onto the BC-250's GPU in the first place and provides benchmarks vs. cloud GPUs.
- [pytorch-dlprim-gfx1013](https://github.com/mxreyer/pytorch-dlprim-gfx1013) documents patches for the employed OpenCL path.

There is a **write-up** of the whole project: [From mining board to multi-user ML box](https://mxreyer.github.io/blog/bc250-ml-box/)
  ([source](https://github.com/mxreyer/blog)).

## Architecture, end to end

```
                    AsRock BC-250  ·  Fedora 44  ·  amdgpu  ·  Mesa rusticl on radeonsi
 ┌───────────────────────────────────────────────────────────────────────────────────────┐
 │                                                                                       │
 │   LAN  ──────✕  nothing listens for the Hub (no Ingress, Traefik disabled)            │
 │                                                                                       │
 │                                                ┌──────────────────────────┐           │
 │   tailnet ──HTTPS(:443)──▶  tailscale  ──────▶  hub pod                   │           │
 │   (Serve, real cert)        sidecar   loopback │   jupyterhub + proxy     │           │
 │                          (in the hub pod)      │   + idle-culler          │           │
 │                                                │   KubeSpawner ──────┐    │           │
 │                                                └─────────────────────┼────┘           │
 │                                 ┌────────────────────────────────────┘                │
 │                                 │   via RBAC (Role, namespaced)                       │
 │                                 ▼                                                     │
 │                     ┌────────────────────────┐                                        │
 │                     │  jupyter-<user> pod    │ (one per logged-in user)               │
 │                     │  PyTorch on ocl:0      │                                        │
 │                     │  PVC  claim-<user>     │                                        │
 │                     │  requests devic.es/dri │                                        │
 │                     └───────────┬────────────┘                                        │
 │                                 ▼                                                     │
 │                   generic-device-plugin (DaemonSet)                                   │
 │                                 ▼                                                     │
 │                   /dev/dri/renderD128  ──▶  GPU (gfx1013)                             │
 │                                                                                       │
 │   k3s bundled: CoreDNS · local-path provisioner · metrics-server (Traefik disabled)   │
 └───────────────────────────────────────────────────────────────────────────────────────┘
```

- **Tailnet** clients hit the in-pod Tailscale sidecar over HTTPS; it
  terminates TLS and forwards to the Hub on loopback. This is the only way
  in: the Hub's proxy binds `127.0.0.1`, the `hub` Service carries only the
  cluster-internal Hub API, there is no Ingress, and k3s's Traefik is
  disabled. Why there is no LAN path:
  [SETUP.md step 5](SETUP.md#5-the-objects-k8sjupyterhub).
- The **Hub** spawns a **per-user pod + PVC** on login.
- Each per-user pod **requests the GPU** as `devic.es/dri`, handed over by the
  **device plugin**; the pods themselves are unprivileged.
- **PyTorch** talks to the GPU as `ocl:0` via `pytorch_ocl` → rusticl →
  radeonsi → `amdgpu`.

## OpenCL, not ROCm

gfx1013 is not an officially supported ROCm target, so PyTorch reaches the
GPU through **rusticl** (Mesa's OpenCL implementation) and a patched
[`pytorch_ocl`](https://github.com/artyom-beilis/pytorch_dlprim); how and
why is in [pytorch-gpu-bc250](https://github.com/mxreyer/pytorch-gpu-bc250),
the patches are documented in [pytorch-dlprim-gfx1013](https://github.com/mxreyer/pytorch-dlprim-gfx1013).
For the
Kubernetes side this is a simplification: the OpenCL path needs only the DRI
render node, so exposing the GPU to a pod is a plain device request.

## Prerequisites

- **AsRock BC-250** on Fedora with the `amdgpu` driver up (`/dev/dri/renderD128`
  present), the clock/fan daemon stable under load, and a `render` group at
  GID 105. Mesa, OpenCL and PyTorch come with the notebook image, so they
  don't need installing on the host. Details in
  [SETUP.md](SETUP.md#before-you-start-what-the-host-needs).
- **Docker** and **k3s** (single-node) on the box.
- **Tailscale**: a tailnet and an auth key. It is the Hub's only front door
  by default.
- Recommended, for debugging: PyTorch working on the GPU on bare metal, via
  Stages 1-2 of [pytorch-gpu-bc250](https://github.com/mxreyer/pytorch-gpu-bc250).

## Setup

**Full detail in [SETUP.md](SETUP.md).**

One pass, built bottom-up with a check after each layer:

| Step | Result |
| ---- | ------ |
| 1-2 | k3s installed (Traefik disabled); Hub and notebook images built |
| 3 | The notebook image reaches the GPU under plain Docker |
| 4 | The device plugin advertises the GPU to Kubernetes |
| 5-7 | JupyterHub deployed, reachable over Tailscale only; logging in spawns a per-user pod with a persistent disk and idle culling |
| 8 | That pod computes on the GPU, unprivileged |

## Notes

- Real Kubernetes `Secret` objects are never committed. Files named
  `*.example.txt` are templates that document the keys, nothing more.
- Host-specific values (Tailscale hostname / tailnet / tag, admin username)
  are not in the manifests. They live in the gitignored
  `k8s/env.local`, created from `k8s/env.example`. `k8s/render.sh` writes
  the real `k8s/**/<name>.yaml` from the committed `<name>.yaml.tmpl`
  files. **Run `./k8s/render.sh` after any edit to `env.local` or a
  template.**

## Repository layout

| Path | What it is |
| --- | --- |
| [SETUP.md](SETUP.md) | **End-to-end walkthrough.** Steps 1-8. |
| `k8s/env.example`, `k8s/render.sh` | Host-specific values + the renderer that turns `k8s/**/*.yaml.tmpl` into manifests you can apply. Run `./k8s/render.sh` before the first apply. |
| `k8s/device-plugin/` | `generic-device-plugin` DaemonSet — advertises `devic.es/dri`. Required for any GPU pod (step 4). |
| `k8s/jupyterhub/` | The whole stack (namespace `jupyterhub`): RBAC, ConfigMap, PVC, Deployment (hub + Tailscale sidecar), Service. Tailnet-only. |
| `k8s/jupyterhub/image/` | The Hub image: JupyterHub + `kubespawner` + `idle-culler` + `nativeauthenticator`. |
| `k8s/jupyterhub/notebook-image/` | The `bc250-notebook` image the Hub spawns per user: Fedora + rusticl + torch + patched `pytorch_ocl`. |
| `k8s/jupyterhub/gpu-check.py` | Proves a running user pod is on the GPU, not silently on the CPU (step 8). |

## Related repositories

| Repository | What it is |
| --- | --- |
| [pytorch-gpu-bc250](https://github.com/mxreyer/pytorch-gpu-bc250) | Getting PyTorch onto the BC-250's GPU on bare metal, plus the ResNet-9 / CIFAR-10 benchmark against cloud GPUs (harness, protocol, every result). |
| [pytorch-dlprim-gfx1013](https://github.com/mxreyer/pytorch-dlprim-gfx1013) | The `pytorch_ocl` patches and build script, per-patch benchmark numbers, microbenchmarks and correctness sweeps. The notebook image fetches its `pt_ocl.so` release. |
| [blog](https://github.com/mxreyer/blog) | The write-up of the whole project, [published here](https://mxreyer.github.io/blog/bc250-ml-box/). |

## License

[MIT](LICENSE) — Copyright (c) 2026 mxreyer.

---

*Co-authored with [Claude Code](https://claude.com/claude-code) (Claude Opus 5).*
