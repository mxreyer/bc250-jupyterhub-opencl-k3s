# Setup: JupyterHub with GPU-accelerated PyTorch on BC-250

This walks through turning an AsRock BC-250 mining board into a machine that
serves GPU-accelerated Jupyter notebooks from a single-node Kubernetes
cluster, reachable **only across a Tailscale tailnet, over HTTPS**. There is
no LAN front door: nothing on the box's LAN interface leads to the Hub.

The main objective is **learning** Kubernetes by operating something
real — everything is in plain, readable manifests, not a Helm chart.

The finished layout lives in this repo under `k8s/`. This document is the
narrative — open the manifests for reference.

## Before you start: what the host needs

The notebook image built in step 2 carries the whole GPU software stack
(Mesa rusticl, Mesa's patched libclc, torch 2.4.0, the patched
`pytorch_ocl`, `RUSTICL_ENABLE=radeonsi`). The only thing a pod takes from
the host is the `amdgpu` kernel driver behind `/dev/dri/renderD128`. So the
host needs:

- **AsRock BC-250 on Fedora** with the `amdgpu` driver loaded:
  `ls /dev/dri/` shows `renderD128`.
- The community **clock/fan daemon** running and stable under sustained
  load. Training in a pod loads the GPU exactly as it would on bare metal.
- A **`render` group with GID 105**: `getent group render` prints
  `render:x:105:`. The spawner adds pods to that GID to open the render
  node. If yours differs, change `supplemental_gids` in
  `k8s/jupyterhub/30-configmap.yaml.tmpl` and `--group-add` in the Docker
  smoke test (step 3).
- Optional: the 40 CU / 2.0 GHz unlock from
  [duggasco/bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock).
  Everything works at the stock 24 CUs, just slower.

Mesa, OpenCL, PyTorch and `pt_ocl.so` do **not** need to be installed on the
host. The GPU check that counts is the Docker smoke test in step 3, run against
the freshly built notebook image: it exercises the same device, driver and
userspace a pod will use.

**Recommended, not required:** working through Stages 1-2 of
[**pytorch-gpu-bc250**](https://github.com/mxreyer/pytorch-gpu-bc250/blob/main/SETUP.md)
on the host first. A bare-metal setup is the easiest place to debug the GPU,
and its errors are far more readable than a failing pod's.

Why OpenCL and not ROCm matters here: the BC-250's GPU (**gfx1013**) is not
a ROCm target, so PyTorch reaches it through Mesa's **rusticl** and the
`pytorch_ocl` backend. The OpenCL path needs only the DRI render node
(`/dev/dri/renderD128`), not ROCm's `/dev/kfd`, which turns exposing the GPU
to Kubernetes pods into a plain device request.

## Overview

**Goal:** JupyterHub running as pods on a k3s cluster, reachable over
Tailscale and nowhere else. A user signs up, an admin approves, and logging in
spawns a per-user notebook pod, with its own persistent disk, that runs
PyTorch on the BC-250 GPU as an ordinary unprivileged pod. Idle servers are
culled after an hour.

The steps build the system bottom-up, and each ends with a check, so a
failure always points at the layer just added:

| Step | Result |
| ---- | ------ |
| 1 | k3s installed |
| 2 | Hub and notebook images built and imported into k3s |
| 3 | The notebook image reaches the GPU under plain Docker |
| 4 | Kubernetes advertises the GPU as a schedulable resource |
| 5 | *(reading)* what is in `k8s/jupyterhub/` and why |
| 6 | JupyterHub deployed and answering over Tailscale (HTTPS), and only there |
| 7 | Logged in: a per-user pod with a persistent disk and idle culling |
| 8 | That pod computes on the GPU |

## 1. Install k3s

```bash
curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--disable=traefik" sh -
```

k3s is real, upstream-conformant Kubernetes in one binary. It ships CoreDNS,
a **local-path** storage provisioner, `metrics-server`, and the **Traefik**
ingress controller. We turn Traefik off: an ingress controller exists to
publish Services on the node's `:80`/`:443` to the LAN, and this Hub is
deliberately not published there (see *Tailnet-only* in step 5). With it
disabled, nothing k3s runs for the Hub listens on the LAN.

Already installed k3s with Traefik? Disable it in place and k3s removes it
(if `/etc/rancher/k3s/config.yaml` already has a `disable:` list, add
`traefik` to it instead of appending a second key):

```bash
echo 'disable: [traefik]' | sudo tee -a /etc/rancher/k3s/config.yaml
```

```bash
sudo systemctl restart k3s
```

```bash
sudo kubectl -n kube-system get pods | grep -i traefik   # prints nothing once it's gone
```

## 2. Build the two images

Build both with Docker and import them into k3s's containerd (separate image
stores):

- **`k8s/jupyterhub/image/`** — the Hub: upstream JupyterHub + `kubespawner` +
  `jupyterhub-idle-culler` + `nativeauthenticator`.
- **`k8s/jupyterhub/notebook-image/`** — the per-user server: **`FROM
  fedora:45`** (Mesa 26.2 with rusticl, plus Mesa's patched libclc dropped in
  over Fedora's — see that directory's README), torch 2.4.0 CPU, the patched
  `pytorch_ocl` from
  [pytorch-gpu-bc250](https://github.com/mxreyer/pytorch-gpu-bc250/blob/main/SETUP.md), `jupyterlab`, and `jupyterhub` for the
  `jupyterhub-singleuser` launcher.

```bash
k8s/jupyterhub/image/build.sh
k8s/jupyterhub/notebook-image/build.sh
```

Neither image is in a registry, so the manifests set `imagePullPolicy: Never`.

### Why the notebook image is `FROM fedora:45`

The notebook image (`k8s/jupyterhub/notebook-image/`) is GPU-ready on its
own: it carries its own Mesa userspace (`mesa-libOpenCL`,
`mesa-dri-drivers`, `libclc`, `ocl-icd`), and the only piece it shares with
the host is the `amdgpu` kernel driver behind `/dev/dri/renderD128`. So the
container's Fedora does not have to match the host's — Fedora 45's Mesa 26.2
runs fine on a Fedora 44 kernel, and is what the benchmark numbers were
measured on. All Kubernetes has to do is hand the device to the pod.

## 3. Check the GPU from the notebook image

Before any Kubernetes is involved, confirm the image reaches the GPU
with plain Docker:

```bash
sudo docker run --rm -it \
  --device /dev/dri/renderD128 --group-add 105 \
  bc250-notebook:latest \
  bash -lc 'clinfo -l && python -c "import torch,pytorch_ocl; \
    print(torch.randn(1024,1024,device=\"ocl:0\").sum())"'
```

Expect `clinfo -l` to list `Platform #0: rusticl` with the BC-250 device and
no `Rusticl warning` line, then a number with no compile error. If this fails,
fix it here (host driver, `render` GID) before going further; inside a pod
the same failure is much harder to read.

## 4. Hand the GPU to Kubernetes (`k8s/device-plugin/`)

A plain `hostPath` mount of `/dev/dri` makes the device *file* visible but the
kernel's **device cgroup** still blocks I/O on it. The right tool is a
**device plugin**: a small DaemonSet that advertises the device to the kubelet
as a schedulable resource. Pods *request* it and the kubelet wires it in with
exactly the right permission and nothing more.

This build uses **`generic-device-plugin`** (config-driven, no code). It
advertises `/dev/dri/renderD128` as `devic.es/dri`. Only the plugin DaemonSet
runs privileged; workload pods stay unprivileged.

```bash
sudo kubectl apply -f k8s/device-plugin/
sudo kubectl describe node | grep 'devic.es/dri'
```

Expect two lines reading `10` — from the node's `Capacity:` and
`Allocatable:` sections. `10`, not `1`: the plugin is configured to let up to
10 pods share the single render node (`count: 10` in
`generic-device-plugin.yaml`) — rusticl contexts coexist fine on one device.

Checking this now, before any user pod exists, means a GPU failure in step 8
is about the pod itself, not a node with no GPU to give.

Later, once per-user pods are running, the same grep also matches a third
line from the node's `Allocated resources:` table — formatted
`devic.es/dri  <requests>  <limits>`, e.g. `1  1` for one active pod. That
line reflects current usage, not the `10` total, so don't read it as a
mismatch.

## 5. The objects (`k8s/jupyterhub/`)

| File | Kind | Purpose |
| ---- | ---- | ------- |
| `00-namespace.yaml` | Namespace | `jupyterhub` — holds the Hub *and* every spawned user pod |
| `10-rbac.yaml` | ServiceAccount + Role + RoleBinding | let the Hub drive the k8s API — **in this namespace only** |
| `20-secret.example.txt` | *(doc only)* | documents the `hub-secrets` keys — the real Secret is hand-created below, never committed |
| `30-configmap.yaml` | ConfigMap | the entire `jupyterhub_config.py` |
| `34-tailscale-auth.example.txt` | *(doc only)* | documents the `tailscale-auth` Secret command — the real Secret is hand-created below, never committed |
| `35-tailscale-serve.yaml` | ConfigMap | `serve.json` for the Tailscale sidecar — tailnet `:443` → `127.0.0.1:8000` |
| `40-pvc.yaml` | PVC | the Hub's SQLite state — user table *and* NativeAuthenticator credentials |
| `50-deployment.yaml` | Deployment | one Hub pod: JupyterHub + its HTTP proxy + the culler + the Tailscale sidecar |
| `60-service.yaml` | Service | stable in-cluster address for the Hub API (`:8081`) only — `ClusterIP`, not reachable from the LAN |

**Core concepts:**

- A **Deployment** manages a **ReplicaSet** manages **Pods**, matched by
  label. The Hub is a single-replica Deployment with `strategy: Recreate`
  because it holds a `ReadWriteOnce` state PVC — never two Hub pods at once.
- A pod's IP is disposable. A **Service** gives a fixed virtual IP and DNS
  name (`hub.jupyterhub.svc.cluster.local`) that tracks whichever pods match.
- **Tailnet-only, and how that is enforced.** Nothing in `k8s/jupyterhub/`
  opens a port on the node: there is no Ingress, `NodePort`, `hostPort` or
  `LoadBalancer`. The only way in is the Tailscale sidecar, which reaches the
  Hub's proxy over the pod's own loopback. Three layers make that hold:
  1. **The proxy binds `127.0.0.1`.** `c.JupyterHub.bind_url` is
     `http://127.0.0.1:8000`. The sidecar shares the pod's network namespace,
     so it connects; other pods, and a LAN host that adds a route to the pod
     network, get *connection refused*.
  2. **The proxy is not a Service port.** The `hub` Service publishes only
     the Hub API (`:8081`, which user pods must call back to), and only as a
     cluster-internal `ClusterIP`. There is nothing for an Ingress to point
     at even if someone wrote one.
  3. **No ingress controller.** Traefik is disabled at install (step 1), so
     nothing in k3s listens on the node's `:80`/`:443`.

  Why not also serve the LAN over plain HTTP? It would put passwords,
  session cookies and notebook traffic on the LAN unencrypted, put the login
  and signup pages in front of every LAN device (guests, IoT, anything
  compromised) instead of only the tailnet devices your ACLs allow, and a
  login here is arbitrary code execution on the box. Tailscale gives every
  client HTTPS and device identity for free, so there is no LAN path.

  What still listens on the LAN is k3s itself (the API server on `:6443`,
  the kubelet on `:10250`; both require authentication) and whatever
  the host runs (e.g. `sshd`). Firewall those as you see fit.
- **Persistent Hub state.** A **PersistentVolumeClaim** requests durable disk;
  k3s's `local-path` provisioner satisfies it with a directory on the node.
  `hub-state` holds the SQLite DB (user table + bcrypt credentials) and the
  cookie secret — lose it and every user's tokens are orphaned.
- **RBAC.** A pod can't touch the Kubernetes API by default. The Hub's
  ServiceAccount is bound to a **Role** (namespaced) granting exactly the
  verbs KubeSpawner needs: create/delete pods, PVCs and Secrets; read events
  and pod logs. A `Role`, not `ClusterRole`, so the powers stop at the
  `jupyterhub` namespace — check with `sudo kubectl auth can-i
  --as=system:serviceaccount:jupyterhub:hub create pods -n jupyterhub`.
- **`jupyterhub_config.py`** is JupyterHub's main config file (auth, spawner,
  storage, idle-culler — everything below). It isn't a standalone file in this
  repo: it's inlined as the `jupyterhub_config.py` key inside the `hub-config`
  ConfigMap (`30-configmap.yaml`), mounted read-only into the Hub pod at
  `/srv/jupyterhub/config/`. The container's command loads it explicitly —
  `jupyterhub --config /srv/jupyterhub/config/jupyterhub_config.py`. So to
  change it, edit `30-configmap.yaml.tmpl`, re-run `./k8s/render.sh`,
  re-`apply`, then bump `config-revision` in `50-deployment.yaml.tmpl`
  (or `kubectl rollout restart`) — ConfigMap edits don't restart the pod on
  their own.
- **The spawner.** `KubeSpawner` turns "user logs in" into a Kubernetes API
  call that creates `jupyter-<user>` and `claim-<user>`. The per-user pod spec
  lives in `jupyterhub_config.py` as spawner settings, not as a static
  Deployment.
- **GPU wiring.** The spawner settings in `jupyterhub_config.py` that put a
  user pod on the GPU:

  ```python
  c.KubeSpawner.extra_resource_limits     = {"devic.es/dri": "1"}   # request the render node
  c.KubeSpawner.extra_resource_guarantees = {"devic.es/dri": "1"}
  c.KubeSpawner.environment      = {"RUSTICL_ENABLE": "radeonsi"}
  c.KubeSpawner.supplemental_gids = [105]                           # host "render" group
  c.KubeSpawner.mem_limit = "6G"                                    # GPU buffers count as pod memory
  ```

  Requesting `devic.es/dri` makes the kubelet wire in the render node from
  step 4. It also means a user pod won't schedule at all if the plugin isn't
  running — it stays `Pending`, with no silent CPU-only fallback.
- **Authentication.** `NativeAuthenticator`: users self-register at
  `/hub/signup`, an admin approves at `/hub/authorize`, everyone changes their
  own password at `/hub/change-password`. Credentials (bcrypt) sit in the Hub
  DB on the PVC. One non-obvious setting: `c.Authenticator.allow_all = True`
  is required — JupyterHub 5's outer `check_allowed()` denies everyone
  otherwise, and NativeAuthenticator's signup/approve flow is the real gate.
- **Per-user persistent storage.** `c.KubeSpawner.storage_pvc_ensure = True`
  makes KubeSpawner create a 10Gi `claim-<user>` PVC per login and mount it at
  `/home/jovyan` — k3s's `local-path` provisioner backs it with a directory on
  the node's disk. Notebooks, `pip install`s, and the OpenCL kernel cache
  survive a server restart. `ReadWriteOnce` (one node at a time) is moot on
  this single-node box, but it's why the Hub and every per-user pod are
  "recreate, don't roll" — two pods can't mount the same claim at once.
- **Idle culling.** `jupyterhub-idle-culler` (registered in
  `c.JupyterHub.services` with a scoped role in `c.JupyterHub.load_roles`)
  runs inside the Hub pod and reaches it over loopback, stopping any server
  idle longer than `--timeout=3600` (one hour) — freeing the `devic.es/dri`
  slot and ~1GiB of RAM an idle notebook would otherwise hold.
- **Remote access over Tailscale.** The `tailscale` sidecar shares the Hub
  pod's network namespace and runs Tailscale Serve, which terminates TLS with
  an auto-provisioned certificate for `<node>.<tailnet>.ts.net` and proxies to
  `127.0.0.1:8000` (the Hub's proxy) per `serve.json`
  (ConfigMap `35-tailscale-serve.yaml`); `AllowFunnel: false` keeps it
  tailnet-only. Key settings: `TS_USERSPACE=true` (userspace WireGuard — no
  `/dev/net/tun`, no extra capabilities, same as Tailscale's own Kubernetes
  operator); `TS_KUBE_SECRET=""` (otherwise the image detects Kubernetes and
  crash-loops trying to store node state in a Secret it has no RBAC for);
  `TS_STATE_DIR` on a subdirectory of the Hub's own PVC, so a pod restart
  reconnects as the **same** tailnet node; and
  `c.JupyterHub.public_url = "https://…ts.net/"` in the ConfigMap — without it
  the Hub sees plain HTTP from the sidecar, emits `http://` redirects, and the
  login loops. Because this sidecar is the only front door, it is required:
  without it the Hub runs but nobody can reach it (except via
  `kubectl port-forward` on the box itself, step 6).

## 6. Deploy JupyterHub

### Host-specific values

The committed manifests carry `${TS_*}` / `${HUB_ADMIN}` placeholders. Once,
before applying anything:

```bash
cp k8s/env.example k8s/env.local     # then edit env.local
./k8s/render.sh                       # writes the real k8s/**/<name>.yaml
```

### Namespace

```bash
sudo kubectl apply -f k8s/jupyterhub/00-namespace.yaml
```

### Secrets

The Secret is never committed; `20-secret.example.txt` documents the keys:

```bash
sudo kubectl -n jupyterhub create secret generic hub-secrets \
  --from-literal=CONFIGPROXY_AUTH_TOKEN=$(openssl rand -hex 32) \
  --from-literal=JUPYTERHUB_CRYPT_KEY=$(openssl rand -hex 32)
```

The `tailscale` sidecar in `50-deployment.yaml` — the Hub's only front
door — needs a `tailscale-auth` Secret before you apply anything else. Until
it exists, the `tailscale` container sits in `CreateContainerConfigError` and
the Hub pod never reaches `Ready`. Grab an auth key from [Settings →
Keys](https://login.tailscale.com/admin/settings/keys) → *Generate auth key*
(a `tskey-auth-...` string) and create the Secret now:

```bash
sudo kubectl -n jupyterhub create secret generic tailscale-auth \
  --from-literal=authkey=tskey-auth-XXXXXXXX
```

(`34-tailscale-auth.example.txt` documents the same command, for reference —
don't apply that file itself. See *Remote access over Tailscale* in step 5's
Core concepts for what this Secret is used for.)

Who on the tailnet may reach the Hub is decided by your **tailnet policy
(ACLs)**, not by anything here. The node advertises `TS_TAG` (e.g.
`tag:juphub`); grant `:443` on that tag only to the users or groups who
should have notebooks. The default "allow all" policy lets every device on
your tailnet reach it.

### Apply and verify

```bash
sudo kubectl apply -f k8s/jupyterhub/
```

Verify:

```bash
sudo kubectl -n jupyterhub get deploy,rs,pod,svc,pvc   # hub pod 2/2 Ready
sudo kubectl -n jupyterhub exec deploy/hub -c tailscale -- tailscale serve status
curl -s -o /dev/null -w '%{http_code}\n' https://<TS_HOSTNAME>.<TS_TAILNET>/hub/login   # from a tailnet device: 200
```

`serve status` shows `https://…ts.net →
http://127.0.0.1:8000`; the curl returns `200` with a valid certificate.

Then confirm it is **not** on the LAN. From another LAN machine (not on the
tailnet, or with Tailscale switched off):

```bash
curl -sS -m 5 http://<LAN-IP>/hub/login        # refused (or timeout, if firewalld drops it): nothing on :80
```

```bash
curl -sS -m 5 http://<LAN-IP>:8000/hub/login   # same: the proxy is not on the node's ports
```

**Break-glass access** (Tailscale down, auth key expired): from the box
itself, `kubectl port-forward` tunnels through the Kubernetes API into the
pod's loopback, so it works with the proxy bound to `127.0.0.1` and, bound to
the box's own `localhost`, opens nothing on the LAN:

```bash
sudo kubectl -n jupyterhub port-forward deploy/hub 8000:8000
```

Then browse `http://localhost:8000` on the box (or over an SSH tunnel:
`ssh -L 8000:localhost:8000 <box>`).

## 7. Log in

From a tailnet device, open `https://<TS_HOSTNAME>.<TS_TAILNET>/hub/login`
and sign up as
`${HUB_ADMIN}` — NativeAuthenticator auto-authorizes any username listed
in `c.Authenticator.admin_users`, so that one account needs no separate
approval. Log in and watch

```bash
sudo kubectl -n jupyterhub get pod -w
```

create `jupyter-<you>`; in it, run `1 + 1`. If the kernel responds, the
path browser → Tailscale sidecar → proxy → singleuser pod works.

> On Fedora, `firewall-cmd --reload` flushes and reinstalls firewalld's
> nftables/iptables rules, wiping whatever k3s's CNI (flannel) had already set
> up — pods can stop reaching each other until k3s re-adds its rules. Add k3s's
> pod/service CIDRs to firewalld's `trusted` zone (no filtering for that purely
> internal traffic) and restart k3s to force it to reinstall its rules:
>
> ```bash
> sudo firewall-cmd --permanent --zone=trusted --add-source=10.42.0.0/16  # pod CIDR
> sudo firewall-cmd --permanent --zone=trusted --add-source=10.43.0.0/16  # service CIDR
> sudo firewall-cmd --reload
> sudo systemctl restart k3s
> ```
>
> (`10.42.0.0/16`/`10.43.0.0/16` are k3s's defaults — use your own if you
> customized `--cluster-cidr`/`--service-cidr` at install time. Verify with
> `sudo firewall-cmd --zone=trusted --list-sources`.)

Confirm per-user persistence and idle culling:

```bash
sudo kubectl -n jupyterhub get pvc -w        # claim-<you> appears on first login
```

Write a file in `/home/jovyan`, stop your server from the Hub UI and start it
again — the file is still there. Leave a server idle past the timeout and
watch the culler delete `jupyter-<you>` (`sudo kubectl -n jupyterhub get pod
-w`).

## 8. Check the GPU from a user pod

Start a server from the Hub (the culler may have stopped the one from step 7),
then run the GPU check inside it:

```bash
sudo kubectl -n jupyterhub cp k8s/jupyterhub/gpu-check.py jupyter-<you>:/tmp/gpu-check.py
sudo kubectl -n jupyterhub exec jupyter-<you> -- python /tmp/gpu-check.py
```

GPU GFLOP/s should be several times the CPU figure — the same numbers
pytorch-gpu-bc250 reports on bare metal. Confirm the pod's `securityContext`
has no `privileged`, and `/dev/dri/` inside the pod contains only
`renderD128`.

## Done!

That's the whole system: see [README.md](README.md#architecture-end-to-end)
for the end-to-end architecture diagram.

## Managing users

JupyterHub authenticates with **NativeAuthenticator** (see the Authentication
bullet in step 5's Core concepts) — everyone manages their own account, so
day-to-day administration rarely touches `kubectl`:

- **`/hub/signup`** — anyone creates an account (username + password).
  `c.NativeAuthenticator.open_signup = False`, so new accounts sit pending
  until an admin approves them.
- **`/hub/authorize`** — an admin approves (or denies) pending signups.
- **`/hub/change-password`** — any logged-in user rotates their own password.
- **`/hub/admin`** — admin dashboard: list/approve/delete users, start/stop
  servers.
- **Admins** are the usernames in `c.Authenticator.admin_users`
  (`${HUB_ADMIN}`, set in `k8s/env.local`) — auto-approved on signup, and the
  only accounts that can reach `/hub/authorize` and `/hub/admin`. Add more by
  editing that set in `30-configmap.yaml.tmpl`, re-running `render.sh`,
  re-`apply`-ing, and bumping `config-revision` in
  `50-deployment.yaml.tmpl`.
- Password rules and brute-force lockout live in the same ConfigMap:
  minimum length 10, a common-password check, and a 10-minute lockout after 5
  failed attempts (`c.NativeAuthenticator.allowed_failed_logins` /
  `seconds_before_next_try`).
- Credentials (bcrypt) and approval state sit in the Hub's SQLite DB on the
  `hub-state` PVC — durable across pod restarts, lost only if that PVC is
  deleted.

## Operating it

```bash
# everything at a glance
sudo kubectl -n jupyterhub get pods,pvc

# the only front door (tailnet)
#   https://<TS_HOSTNAME>.<TS_TAILNET>
# break-glass from the box itself, opens nothing on the LAN:
#   sudo kubectl -n jupyterhub port-forward deploy/hub 8000:8000

# user management (signup/approve/admin) — see "Managing users" above

# rebuild the hub / notebook image after changing it, then restart the Hub
# (the new notebook image is picked up on the next server start)
k8s/jupyterhub/image/build.sh
k8s/jupyterhub/notebook-image/build.sh
sudo kubectl -n jupyterhub rollout restart deploy/hub

# re-apply all manifests (run render.sh first if env.local or a *.tmpl changed;
# the *.example.txt templates are skipped by extension, so real Secrets are
# never clobbered)
./k8s/render.sh
sudo kubectl apply -f k8s/device-plugin/ -f k8s/jupyterhub/

# check the Hub is still tailnet-only: no ingress anywhere, no traefik
sudo kubectl get ingress -A
sudo kubectl -n kube-system get pods | grep -i traefik

# GPU sanity from inside a running user pod
sudo kubectl -n jupyterhub exec jupyter-<user> -- python /tmp/gpu-check.py

# after any firewalld reload on this box
sudo systemctl restart k3s
```

---

*Co-authored with [Claude Code](https://claude.com/claude-code) (Claude Opus 5).*
