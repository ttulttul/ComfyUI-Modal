# ComfyUI Modal-Sync

## What's New

- **Multi-backend mapped execution**: Workflows using **Modal Map Input** now automatically distribute mapped items across **all compatible remote configurations** connected to your **Remote Execution Configurator** — even across different back-end types at the same time (for example, spreading a batch across two self-hosted **SSH** workstations, a **Google Colab** pool, and **Modal** concurrently). Assets and run-once setup phases are prepared on each participating remote, and every lane pulls items from a shared queue as soon as it is free.

## Breaking Change: Remote Execution Configurator Required

> [!IMPORTANT]
> Starting with version 0.4.0, every workflow that uses remote execution must include a **Remote Execution Configurator** connected to at least one **Modal Configuration**, **Vast.ai Configuration**, **Google Colab Configuration**, or **SSH Configuration** node. Existing workflows that relied only on the legacy workflow-wide provider and GPU settings must add and connect these nodes before they can run remotely. Optional storage backends, including **R2 Storage Configuration**, connect to the same Configurator.

> [!WARNING]
> This project is still alpha. Expect missing features, rough edges, and breaking changes.

ComfyUI Modal-Sync is a ComfyUI custom node extension that runs selected parts of a workflow on remote GPUs. Mark the expensive nodes for remote execution — or let the planner place them automatically — and queue the workflow as usual. The extension partitions the graph, syncs the required models and custom nodes, executes the remote portions on the back-end of your choice, and streams progress, previews, and outputs back into your local ComfyUI session.

Four execution back-ends are supported today:

- **Modal** — serverless GPU containers with automatic deployment and scale-to-zero
- **Self-hosted SSH hosts** — your own machines, reached over plain SSH and running fingerprinted Docker workers
- **Vast.ai** — marketplace GPU instances rented automatically, priced and selected per workflow
- **Google Colab** — Colab GPU runtimes (T4, L4, A100, G4, H100) allocated through the Colab CLI and billed in compute units

The back-end layer is pluggable. Each provider implements only host discovery, provisioning, and transport; graph partitioning, cost-aware scheduling, asset sync, serialization, progress streaming, cancellation, and output handling are shared across all providers. This makes it practical to add more back-ends in the future. (The project began as a Modal integration — hence the name — and Modal is now one provider among several.)

## Table of Contents

- [What's New](#whats-new)
- [Breaking Change: Remote Execution Configurator Required](#breaking-change-remote-execution-configurator-required)
- [Quick Start (Modal)](#quick-start-modal)
- [Highlights](#highlights)
- [How It Works](#how-it-works)
- [Installation](#installation)
- [Execution Back-Ends](#execution-back-ends)
  - [Workflow Capacity Configuration](#workflow-capacity-configuration)
  - [Modal](#modal)
    - [Example: A Modal Workflow](#example-a-modal-workflow)
    - [Cooldowns](#cooldowns)
    - [Cold Starts And Snapshots](#cold-starts-and-snapshots)
  - [Self-Hosted SSH Hosts](#self-hosted-ssh-hosts)
    - [Example: A Linux Workstation Over SSH](#example-a-linux-workstation-over-ssh)
  - [Vast.ai](#vastai)
  - [Google Colab](#google-colab)
  - [Cost- And Capability-Aware Scheduling](#cost--and-capability-aware-scheduling)
- [Using It In ComfyUI](#using-it-in-comfyui)
  - [Marking Nodes For Remote Execution](#marking-nodes-for-remote-execution)
  - [Canvas State](#canvas-state)
  - [Remote Execution Configurator Panel](#remote-execution-configurator-panel)
  - [Batched And Mapped Workflows](#batched-and-mapped-workflows)
    - [How Modal Map Input works](#how-modal-map-input-works)
    - [Zipping several inputs with a Modal Input Channel](#zipping-several-inputs-with-a-modal-input-channel)
    - [Running every combination](#running-every-combination)
    - [Example: Seed And Prompt Variations With Progressive Preview](#example-seed-and-prompt-variations-with-progressive-preview)
  - [Remote Progressive Preview](#remote-progressive-preview)
- [LLM Nodes](#llm-nodes)
  - [Modal LLM](#modal-llm)
  - [Modal Endpoint Chat](#modal-endpoint-chat)
- [Asset And Custom Node Sync](#asset-and-custom-node-sync)
  - [Synchronizing Extra Folders](#synchronizing-extra-folders)
  - [Optional Cloudflare R2 Backing Cache](#optional-cloudflare-r2-backing-cache)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Current Limitations](#current-limitations)

## Quick Start (Modal)

1. Clone this repository into ComfyUI's `custom_nodes/` directory (see [Installation](#installation)).
2. Authenticate Modal once: `<comfyui-venv>/bin/python -m modal setup`.
3. If remote nodes need API keys, create the `comfy` secret collection from your `.env` (see [Modal](#modal)).
4. Restart ComfyUI. Remote execution is the default; leave `COMFY_MODAL_EXECUTION_MODE` unset or set it to `remote`.
5. In the workflow, add a **Remote Execution Configurator** and a **Modal Configuration** (choose the GPU and how many containers may run at once), and connect them.
6. Turn on the `REMOTE` switch in the title bar of each expensive node, or use `Enable on Upstream Nodes`, then queue the workflow as usual.

The first run deploys the Modal app and boots its containers from scratch. Later cold starts restore from memory snapshots and are much faster; see [Cold Starts And Snapshots](#cold-starts-and-snapshots).

A minimal Modal workflow looks like this. The eight blue-bordered nodes have `REMOTE` enabled and run as one remote component. **Save Image** stays local, and the **Modal Configuration** feeds the **Remote Execution Configurator**, which shows the plan once you queue:

![A minimal text-to-image workflow configured for Modal](docs/images/modal-setup.png)

## Highlights

- A `REMOTE` node toggle, workflow-scoped provider capacity, and optional fully automatic node placement
- Three interchangeable back-ends — Modal, self-hosted SSH hosts, and Vast.ai — behind one shared planner and transport layer
- Capability- and cost-aware scheduling: the planner checks VRAM/RAM requirements against each candidate and picks the lowest predicted total cost
- Automatic sync of referenced model files and, optionally, your `custom_nodes/` packages
- Streamed remote status, sampler progress, preview images, and UI payloads rendered live on the local canvas
- Data-parallel fan-out with `Modal Map Input`, lists zipped item by item through a `Modal Input Channel`, and a `Remote Progressive Preview` that fills one slot per item as it finishes ([example](#example-seed-and-prompt-variations-with-progressive-preview))
- A resident `Modal LLM` node for text, image, video, and file understanding — locally on Apple Silicon or on the same remote GPU as the rest of the component
- A `Modal Endpoint Chat` node for inference through Modal hosted-model endpoints
- A local in-process execution mode for development and testing, no credentials required

## How It Works

Remote execution is component-based: contiguous groups of marked nodes become *remote components*, and each component runs as a unit on one back-end. When a prompt is queued:

1. The frontend sends the prompt and workflow metadata to `POST /modal/queue_prompt` instead of the normal queue route.
2. Remote markers are resolved onto queued prompt node ids, including nodes nested inside subgraphs.
3. Marked nodes are partitioned into components. Edges carrying large tensor or media values (`LATENT`, `IMAGE`, `VIDEO`, …) are kept inside one component where possible; components also expand upstream across values that cannot cross the local/remote boundary, such as `MODEL`, `CLIP`, `VAE`, and `CONDITIONING`.
4. The planner assigns each component to a back-end according to the workflow's provider policy, hardware compatibility, and predicted cost.
5. Referenced model assets — and, when enabled, custom-node packages — are synced to the selected back-end's storage.
6. Each component is replaced with a generated proxy node, and the rewritten prompt is submitted to ComfyUI's normal execution queue.
7. Local nodes run normally. When a proxy is reached, it dispatches the component remotely, relays streamed progress and previews, and materializes remote outputs — including generated files, which are downloaded into your local `output/` directory — back into the local graph. Downloaded files are named `remote-<install id>-gpu-<GPU>-<time>-<original name>`, where `<GPU>` is the GPU the worker actually ran on as reported by `nvidia-smi` (for example `l4` on a Colab L4), whichever back-end ran it. If the worker cannot report its GPU, the `-gpu-<GPU>` part is left out.

Values crossing the local/remote boundary must be transportable. Supported types are `IMAGE`, `VIDEO`, `AUDIO`, `MASK`, `LATENT`, `SIGMAS`, `INT`, `FLOAT`, `BOOLEAN`, and `STRING`. Binary tensor payloads are streamed directly from contiguous CPU storage into one pre-sized envelope on send and copied once into owned CPU storage on receive, avoiding extra host copies for large image and video tensors. Runtime objects such as `MODEL`, `CONDITIONING`, `CLIP`, and `VAE` cannot cross the boundary; Modal-Sync either expands the remote component so they are produced remotely, or fails queue-time validation with a boundary error.

List-valued transportable outputs cross through ComfyUI normally, even when both components use the same remote environment. This preserves ComfyUI's `OUTPUT_IS_LIST` item mapping and cache behavior; provider-local session bridges remain reserved for values whose scalar/list identity is unchanged by replacing the value with one bridge reference.

When one component's output feeds only another component on the same remote environment, the value stays on the remote side as a small durable reference instead of round-tripping through the local machine. Modal can also use its shared durable store to download the same value asynchronously for an independent local branch. Vast and SSH workers have provider-local bridge stores, so a transportable output that also feeds a local preview, save, or other local-only branch instead crosses through ComfyUI normally.

## Installation

Install this repository under ComfyUI's `custom_nodes/` directory and restart ComfyUI:

```bash
cd ~/git/ComfyUI/custom_nodes
git clone <this-repo-url> ComfyUI-Modal
```

Remote execution is the default, so marked components run on the configured back-ends without extra setup. On first start in remote mode, Modal-Sync installs the pinned Modal SDK if it is missing.

Local mode is only for developing the extension itself. It runs the full pipeline (marker resolution, prompt rewrite, sync planning, serialization, and proxy execution), but executes the rewritten components inside the local ComfyUI process, so it needs no credentials. Opt in explicitly in the environment that launches ComfyUI:

```bash
export COMFY_MODAL_EXECUTION_MODE=local
```

## Execution Back-Ends

### Workflow Capacity Configuration

New workflows declare every available remote capacity pool explicitly:

1. Add a **Remote Execution Configurator** node.
2. Add any number of **Modal Configuration**, **Vast.ai Configuration**, **Google Colab Configuration**, and **SSH Configuration** nodes.
3. Optionally add an **R2 Storage Configuration** node to provide shared object storage to Vast.ai, Google Colab, and SSH targets.
4. Optionally add one **Synchronize Folder** node per extra folder that remote workers need (see [Synchronizing Extra Folders](#synchronizing-extra-folders)).
5. Connect every capacity, storage, and folder node's `REMOTE_CONFIGURATION` output to the configurator's growing input group.

The connected graph is authoritative. Connecting only Modal configurations produces a Modal-only plan; connecting several providers lets the planner choose among all of them. Each capacity configuration has its own name and limit, so one workflow can offer several Modal GPU types, several independent Vast marketplace searches, and several SSH hosts at the same time. Storage configurations are sibling values in the same configurator but never become scheduler targets or contribute capacity. All configuration nodes are concrete ComfyUI v3 data nodes, so the branch remains valid when ComfyUI executes it after queue-time planning.

Capacity limits are concurrency ceilings, not eager provisioning requests. Modal containers scale as work needs them, Vast instances are quoted during planning and rented only for selected slots, and SSH worker containers are prepared lazily on the declared host. Sequential components can reuse one slot; parallel components consume distinct slots or wait when that is cheaper than another environment.

The planner compiles configuration inputs before ordinary ComfyUI node execution, resolves the complete component DAG, and assigns every component before it performs a billable Vast acquisition. Hard provider, VRAM, RAM, and architecture constraints are applied before cost ranking. The `REMOTE_CONFIGURATION_SET` output is also available to local graph consumers for inspection.

**Automatically place eligible nodes** remains an independent workflow option. Leave it off to mark component boundaries with `REMOTE`, or enable it from the **Remote Execution** menu to let the planner select eligible nodes.

Workflows saved before the configurator was introduced continue to use their saved provider policy, workflow Modal GPU, disconnected Vast lease nodes, and installation-wide SSH registry. When a configurator is present, those legacy capacity sources are not added to the new plan.

### Modal

Authentication is user-managed — run Modal's setup once if the current user does not already have working credentials:

```bash
<comfyui-venv>/bin/python -m modal setup
```

If the pinned Modal SDK (`modal==1.4.2`) is not importable when ComfyUI starts in remote mode, Modal-Sync installs it into the ComfyUI Python environment automatically (preferring `uv pip`, falling back to `pip`).

Remote workers receive workflow API keys through a named Modal secret collection. Create the default `comfy` collection once from ComfyUI's local `.env` file (the file itself is never copied into the image):

```bash
<comfyui-venv>/bin/python -m modal secret create comfy \
  --from-dotenv /path/to/ComfyUI/.env
```

Every key in the collection is available to remote custom nodes through `os.environ`. To use a different collection, set `COMFY_MODAL_SECRET_NAME` before starting ComfyUI.

Each ComfyUI installation gets its own persistent Modal app name, derived from an identity file in the ComfyUI user directory, so multiple installations do not collide. Set `COMFY_MODAL_APP_NAME` to share or externally manage a deployment.

Each **Modal Configuration** selects a GPU type and maximum concurrent container count. Every GPU target gets its own deployed app, so several configurations can contribute different Modal GPU types to the same plan. First-run auto-deploy is enabled by default and also replaces stale or incompatible deployments; after upgrading this node pack, redeploy once (or leave `COMFY_MODAL_AUTO_DEPLOY=true`) so remote workers pick up the new code. Warm containers reuse loaded models across compatible requests and scale down to zero after an idle window. That window comes from the Modal Configuration node's cooldowns below, or from `COMFY_MODAL_SCALEDOWN_WINDOW` (default 600 seconds) for workflows without one.

#### Example: A Modal Workflow

While the remote component runs, the sampling node turns purple and the Configurator shows the live plan: the selected GPU, predicted time and cost, and the running container with its **KILL** button.

![The Modal example while the sampler runs on an RTX PRO 6000](docs/images/modal-running.png)

When the run finishes, the image is downloaded into the local `output/` directory and appears in the local **Save Image** node:

![The Modal example after a successful run](docs/images/modal-finished.png)

#### Instance count

`instance_count` caps the GPU containers one Modal Configuration keeps busy. It is enforced on the ComfyUI host for each call and is not part of the deployed app, so workflows with different counts share one app per GPU type and changing the count never redeploys it. Two mechanisms work together:

- **One container pool per workflow.** Modal gives each distinct `RemoteEngine` parameter set (loader snapshot profile, snapshot mode, pool) its own containers. Remote components that load no models, such as a remote Save Image, therefore inherit the workflow's loader snapshot profile and run in the same containers as the samplers, instead of opening a second pool.
- **A host-side slot limit.** Every Modal call from ComfyUI holds one of `instance_count` slots for its deployed app while it runs. Mapped components that run side by side share those slots, so busy containers never exceed the limit, even when a workflow mixes several loader profiles. In that mixed case, idle containers from an earlier profile can stay warm until their cooldown ends; the planner logs a warning when this can happen. Warmups, speculative prewarms and local-gap keepalive pings count against the same slots, but never wait for one: when every slot is busy they are skipped, because the busy containers are already warm and another call would start an extra container.

#### Cooldowns

The Modal Configuration node's advanced settings control how long idle workers stay warm:

| Setting | Default | Meaning |
| --- | --- | --- |
| `global_cooldown` | `60` | Idle seconds before any Modal worker in this pool scales down. |
| `reserve_cooldown_count` | `0` | How many workers use `reserve_cooldown` instead (at most `instance_count`). They are the first N slots of one worker pool per prompt: the mapped lanes when the prompt has mapped work, otherwise the ordinary ComfyUI workers, otherwise the LLM workers. |
| `reserve_cooldown` | `300` | Idle seconds before a reserved worker scales down. |

Set a small `reserve_cooldown_count` with a long `reserve_cooldown` to keep a few always-warm workers while the rest of the pool releases its GPUs quickly. Cooldowns apply per call (Modal `with_options(scaledown_window=...)`), so changing them never redeploys the app. They override `COMFY_MODAL_SCALEDOWN_WINDOW` for workflows that use a Modal Configuration node, including pools that wait across a local gap: those stay warm through the gap via keepalive pulses (stopped when the prompt ends) and then release after the same cooldown.

#### Cold Starts And Snapshots

Modal-Sync uses Modal's CPU and GPU memory snapshots. A new container resumes with ComfyUI initialized and the workflow's model loaders already in GPU memory, instead of booting from scratch.

- **One snapshot per pool.** Every ComfyUI lane, including static phases and mapped lanes, shares one container pool and therefore one snapshot. LLM lanes use a second pool. Reserved workers form their own pool, because Modal treats each cooldown override as a separate function.
- **Deploys reset snapshots.** After a deploy, each pool's first container boots fully (roughly 30–50 s on an RTX PRO 6000) and captures a new snapshot.
- **Snapshots follow the cloud provider, not the region.** A snapshot restores in any region on the same cloud provider. When Modal places a container on a provider the pool has not used since the deploy, that container boots fully and captures a snapshot for the provider. After that, restored lanes typically start work 5–15 s after dispatch.
- **GPU capacity still matters.** A container can wait for Modal to find a free GPU of the requested type, and no snapshot avoids that wait.

Each container logs one line describing how it started: `Modal container startup kind=boot|snapshot-created|restore`, with the region, cloud provider, GPU, and bound Modal function. A restore also names where its snapshot was captured. Set `COMFY_MODAL_STREAM_REMOTE_CONTAINER_LOGS=true` to mirror these lines into the local ComfyUI log, or read them with `modal container logs <container-id>`.

### Self-Hosted SSH Hosts

Self-hosted execution runs the same workers on machines you control, reached over SSH and managed through Docker. Add one **SSH Configuration** per machine and connect it to the configurator. The extension deliberately stores no passwords or private-key paths — authentication, jump hosts, ports, and key selection stay in your normal SSH agent and `~/.ssh/config`.

The installation-wide **Settings → Remote Execution: SSH environments** manager remains available for legacy workflows and host preflight. New configured workflows carry their own credential-free SSH destination and scheduling snapshot, including the probed GPU capabilities, so their execution does not depend on mutating that global registry. Older queued payloads without a capability snapshot are re-probed before launch. GPU workers are always started with the selected GPU device request; missing GPU/runtime capability is an explicit setup error instead of a silent CPU-only container. The worker image pins `comfy-aimdo==0.6.0` and `comfy-kitchen==0.2.40` and validates their storage and INT8 encoder APIs alongside PyAV during image construction.

Worker images embed every file beneath ComfyUI's curated runtime package directories, including tokenizer vocabularies, model configuration JSON, SentencePiece data, and other non-Python resources. Those files participate in the runtime fingerprint, so adding or changing required package data automatically replaces a stale SSH worker and is reflected in the next published Vast worker image. The heavyweight apt, pinned PyTorch, CUDA, accelerator, and custom-requirement stack is retained as a separately fingerprinted dependency image: locally on self-hosted SSH machines and under a `deps-<fingerprint>` registry tag for published Vast images. A normal source edit therefore rebuilds only the roughly 52 MiB source overlay; the multi-gigabyte base is rebuilt and pushed only when its dependency inputs change. The pinned PyTorch stack is installed before general runtime and custom-node requirements so their dependency resolution cannot silently select a different Torch build. Before a self-hosted build, superseded local images tagged and labeled by this extension are removed when Docker no longer has a container reference to them, bounding the retained cache without pruning unrelated host images. The image also retains an explicit `gcc`/`g++` build toolchain and exports `CC`/`CXX`, because Triton may compile native launchers lazily when a ComfyUI node first executes; the dependency build validates that toolchain before publication.

**Modal Map Input** works on SSH and Vast targets too. The host splits the mapped list and sends one item at a time to the assigned worker, which keeps the component's loaded models in its remote session between items. Item results stream back to a **Remote Progressive Preview** exactly as they do on Modal.

Parallel components assigned to the same SSH worker slot share one lifecycle operation. If two launchers race for the deterministic container name, the loser adopts the correctly labeled, fingerprint-matching worker that won the race; containers without the configured environment ownership label are never removed automatically.

Each host must provide:

- Linux on `x86_64`
- a non-interactive SSH login with an already trusted host key
- a working Docker CLI and daemon with the active context's built-in Buildx builder available to that login (including a `rootless` context)
- NVIDIA drivers plus Docker's NVIDIA runtime or CDI configuration for GPU work
- outbound package/image access during the first worker build

Use **Save and probe** to discover CPU architecture, RAM, Docker disk and runtime state, and each GPU's name, compute capability, driver, and total/free VRAM. Use **Build / update worker** to build the host's worker image and start a persistent container — or skip it, since the first component assigned to the host builds the same image automatically.

The host form also controls placement:

- **Cost USD/hour** — used for cost-based planning. Leaving it blank means "unknown," not zero, so an unpriced host is not mistaken for a free one.
- **Max workers** — how many worker containers the planner may address; workers are distributed across the discovered GPUs.
- **Reserve VRAM GB** — capacity withheld from compatibility checks, e.g. for desktop use.
- **Tags**, **Enabled**, and **Drain** — placement metadata and safe admission controls. Draining blocks new components without killing a running worker.

**Refresh workers** and **Stop workers** operate only on containers carrying this extension's ownership label, so they cannot touch unrelated Docker workloads. Worker images are immutable and fingerprinted from the node-pack source, ComfyUI source, custom-node requirements, and runtime settings; a fingerprint change replaces the worker while its named storage volume is retained. All traffic travels over the existing SSH connection — no daemon TCP port, worker port, or inbound firewall rule is required.

SSH commands share one persistent connection per host (`ControlMaster=auto`, `ControlPersist=10m`, socket at `~/.ssh/comfy-modal-cm-%C`). A run therefore authenticates once instead of once per Docker command, which matters for agents that prompt or rate-limit, such as 1Password. If SSH itself fails to connect or authenticate (exit status 255 with an auth or connection error), the command is retried after 1, 2, 4, 8 and 16 seconds before the error is raised. Failures of the remote command itself are never retried.

#### Example: A Linux Workstation Over SSH

The same graph runs on a self-hosted Linux machine by swapping the **Modal Configuration** for an **SSH Configuration**. Here `ssh_target` is an alias from `~/.ssh/config` for a workstation with an RTX 4090. The models are the 8-bit Flux Klein and Qwen3-VL-4B encoder, which fit within the card's 24 GB.

![A minimal workflow configured for a Linux host over SSH](docs/images/linux-setup.png)

On the first run, the nodes turn orange while the referenced models upload to the host. Later runs reuse the content-addressed copies already stored there.

![The SSH example while models upload to the host](docs/images/linux-syncing.png)

![The SSH example after a successful run](docs/images/linux-finished.png)

Worker environment secrets are administrator-managed: the optional **Remote Docker env file** field names a file that already exists on the host and is passed to Docker's `--env-file`. Its contents never cross the API or enter the workflow.

### Vast.ai

Vast.ai capacity is declared with one or more **Vast.ai Configuration** nodes connected to the configurator. Each node declares an independent named marketplace search and maximum instance count. Marketplace selectors default to the explicit value **Any**, so a new profile starts broad and the user can add GPU-count, per-GPU VRAM, TFLOPS, RAM, reliability, duration, price, verification, location, or network constraints one at a time. The advanced **Excluded country codes** box sends Vast's `geolocation.notin` filter and defaults to `CN, RU`, avoiding regions where Hugging Face and other model origins are commonly inaccessible; clear the box to allow every country. Disk allocation, idle retention, and the maximum number of managed instances remain required launch/lifecycle controls. **Any** hourly price removes the hard spending ceiling; offers are still ranked by price, but a Vast-only workflow may rent an expensive offer when no cheaper capacity exists.

The typed node remains local and travels to the planner only through its configurator connection. The older disconnected **Vast.ai Lease Configuration** node and its Markdown selection output remain supported for legacy workflows.

Marketplace searches for the distinct effective resource profiles in one plan run in parallel, with a maximum of eight concurrent requests. Successful results, including an empty result, are cached in the ComfyUI process for 60 minutes and shared across workflow submissions. Lease selection and acquisition remain ordered so later components can reuse capacity rented by earlier components. Restart ComfyUI to clear the in-memory cache; a rental availability race automatically forces one fresh marketplace search.

At queue time the planner raises **Any** or lower VRAM and RAM floors to whatever the workflow's models actually require, queries current on-demand offers, and revalidates every enabled constraint locally. Cross-provider selection compares Vast's effective hourly compute price over the predicted execution time; configured idle retention is tracked as a separate billing estimate and does not make Vast appear more expensive than Modal or SSH during placement. Numeric memory constraints use GiB, matching the existing scheduler and Vast offer-capacity calculations. Vast's marketed GPU names do not always equal their reported capacity exactly; for example, a reported 95.x GiB card does not satisfy a literal 96 GiB floor. The default idle retention is 24 hours, after which an in-instance watchdog destroys the idle lease.

<details>
<summary>How Vast startup, retries, cancellation, and worker-image freshness work</summary>

Vast startup uses every available lifecycle field instead of relying only on `actual_status`. Legitimate image-download and loading states retain the full configured readiness window, while an instance that continuously reports no lifecycle state, provider message, or SSH host fails after a two-minute grace period. When Vast publishes both a direct public mapping for container port 22 and an SSH proxy, the controller uses the same direct endpoint shown in the Vast console; this avoids stale proxy endpoints that close every handshake. Vast's SSH launch mode injects the account key before running the configured `onstart` script; that script normalizes `/root`, `.ssh`, and `authorized_keys` ownership and modes before starting the worker, preventing `sshd` StrictModes failures inherited from a custom image. Before every worker-readiness SSH probe, the controller rechecks that the exact Vast contract still exists. A contract that disappears during provider startup or worker initialization is removed from the local registry immediately, its marketplace offer is excluded, and the next compatible offer is cold-started as a replacement. A contract that remains non-SSH-ready for the configured startup window, or cannot initialize its worker afterward, is marked unusable and terminated through the Vast API before the controller cold-starts one replacement from a different offer. A reused contract consumes only the remainder of its original startup window, so restarting ComfyUI cannot restart the full wait. If the replacement also fails, acquisition stops with the failed instance IDs, cleanup outcome, and final provider/setup cause instead of entering an unbounded rental loop. Worker-readiness polling makes one connection per interval rather than nesting the normal command retry budget inside every probe. Commands on an established worker and interrupted asset transfers still retry transient connection closures.

Direct Vast SSH operations tolerate bounded connection-level closures, resets, and handshake interruptions with jittered exponential retries. Worker-readiness SSH probes start one second apart and multiply the interval by 1.5 after every unsuccessful attempt, with each failure and next delay streamed to the workflow UI. Vast's direct public port mapping remains preferred, but the controller also retains the provider's `ssh*.vast.ai` proxy endpoint; if the direct readiness probe fails while the proxy succeeds, the proxy becomes the persisted endpoint for staging, execution, transfers, and watchdog updates. Authentication rejection and deterministic remote-command failures remain immediate. Streamed uploads reopen the local source from byte zero on every attempt, and the remote atomic writer verifies the expected byte count before publishing, so a killed connection cannot leave a truncated file at the content-addressed destination.

Cancelling a workflow also cancels queue-time remote preparation. Intentional cancellation remains an interrupted workflow while Vast capacity is being requested or initialized; it is not recast as a provider-acquisition validation failure. File hashing checks the prompt-scoped cancellation signal between chunks, and active Vast SSH uploads or Hugging Face downloads terminate their local SSH process instead of continuing behind ComfyUI's cancelling status. Vast Hugging Face acquisition runs from a small content-addressed tool bundle uploaded by the controller, so an older worker image cannot force a multi-gigabyte fallback upload merely because it lacks the newest materializer module. The launch environment does not overwrite the runtime fingerprint baked into the published worker image. The Vast fingerprint hashes only content that ships in the image: pinned dependency inputs, the extension source digest, and the curated ComfyUI source digest. Modal-only settings such as GPU selection, app and dictionary names, and container counts do not invalidate a functionally identical Vast image. Planning captures this fingerprint once and carries it, together with the selected worker digest, through lease reuse and every invocation instead of hashing the live source tree again during dispatch. Before requesting or reusing billable capacity, the controller reads the public image's OCI manifest and small config blob, selects its `linux/amd64` variant, and compares the baked runtime-fingerprint label without pulling any filesystem layers. The selected platform manifest is resolved to an immutable digest; lease reuse requires that exact digest, and every Vast instance launch uses it rather than a mutable tag. A mismatch is never accepted solely because the protocol number matches: the controller runs the image-build script once for the current fingerprint with the exact Python interpreter hosting ComfyUI, streams build and push output through ComfyUI's remote-preparation progress, adopts the returned immutable digest for the current process, and only then requests capacity. Worker-side validation remains as defense in depth; if it still finds drift, the stale lease is terminated before one replacement attempt. Invoking `sys.executable` directly avoids assumptions about virtualenv location or activation and prevents an obsolete copied `.venv` from hijacking the build. The build subprocess must report the same source fingerprint captured by the parent; if image content changed afterward, publication stops before Docker work or another rental and asks for a restart. Concurrent workflows share the completed publication. This automatic path requires a running Docker service and registry push credentials on the ComfyUI host; if any prerequisite or publication step fails, the workflow stops with the exact manual recovery command instead of executing on stale source. Stale registry entries are discarded whether Vast reports a missing contract through HTTP 404 or its v0 `instances: null` response.

</details>

Set credentials and the worker image in the ComfyUI process environment. Neither value is written to workflows, the lease registry, API responses, or logs:

```bash
export VAST_API_KEY='...'
export COMFY_MODAL_VAST_IMAGE='ghcr.io/owner/comfy-modal-worker@sha256:...'
```

Build the shared SSH/Vast worker image locally, push it to a registry, and use the digest printed by the script (the image must be readable by the rented instance; the current implementation supports public images):

```bash
uv run python scripts/build_vast_worker_image.py --push
```

The builder always targets `linux/amd64`, including when it runs on an Apple Silicon Mac, because Vast GPU hosts and the pinned CUDA/vLLM wheels are x86_64. The active local Docker engine, including OrbStack or Docker Desktop, supplies cross-architecture emulation for the build. Build and push output is streamed while it runs. `--tag` is optional. When omitted, its effective default is `ghcr.io/<owner>/comfy-modal-worker:v<version>`: the builder reads `<version>` from `project.version` and `<owner>` from the GitHub Repository URL in `pyproject.toml`. Use `--owner` or `--tag-template` to change those derived defaults, or pass `--tag` to supply the complete image tag explicitly.

Open **Settings → Remote Execution: Vast.ai leases** to verify the credential, inspect hourly price, activity, and idle deadlines, and destroy expired or idle leases. Manual destruction rechecks the live instance's ownership label and refuses to destroy active work. The same controls are available at `/remote/vast/status`, `/remote/vast/verify`, `/remote/vast/reap`, and `/remote/vast/destroy`.

For offline development and CI, a local API simulator stands in for the live service — see [Development](#development).

### Google Colab

Google Colab capacity is declared with one or more **Google Colab Configuration** nodes connected to the configurator. Each node names a pool, picks one Colab accelerator (`T4`, `L4`, `A100`, `G4`, or `H100`), and sets how many runtimes may run at once (`instance_count`) and how long an idle runtime is kept. When a list-mapped component (`Modal Map Input` or batched boundary inputs) is assigned to a Colab pool with `instance_count > 1`, queue-time planning acquires up to `instance_count` separate runtimes, prepares assets on them concurrently, and spreads mapped items across them in parallel. The controller drives the official [Colab CLI](https://github.com/googlecolab/google-colab-cli): `colab new` allocates a runtime, `colab ssh --proxy-mode` carries every command and the worker relay, and `colab stop` releases it.

Click **Login to Google Colab** on the node. If the CLI is not installed, the node first installs `google-colab-cli` into a private virtual environment under `<ComfyUI user directory>/comfyui-modal/colab-cli/`. It uses `uv` when available, or ComfyUI's own Python when that is 3.12 or newer. Your global tools and ComfyUI's environment are left alone. The node then opens Google's sign-in page in a popup. After you approve access, Google shows an authorization code; paste it into the dialog on the node. The code goes straight to the waiting `colab` process, which stores the token in your OS keyring exactly as `colab` does on its own. This extension never stores the token; only the optional Google Cloud Storage cache (below) borrows short-lived access tokens from the CLI, in memory. A queued workflow also installs the CLI on demand, but only the Login button can sign in.

Once you are signed in, the same button reads **Sign out of Colab (your account)**. Clicking it asks for confirmation, stops every Colab runtime this ComfyUI started, then runs `colab logout`. Runtimes are stopped first because `colab logout` leaves them running, and a signed-out CLI could no longer stop them, so they would keep spending compute units. Sign-out is refused while a workflow is running on a Colab runtime. The token is shared through the OS keyring, so signing out also signs out any other ComfyUI or terminal on this computer that uses the Colab CLI.

The signed-in account is never saved with a workflow. It appears only in the button's on-screen label, is never part of the node's saved values, and is not written into workflows, queued prompts, or the workflow metadata ComfyUI embeds in output images. The OAuth token never reaches the browser at all.

> **Accept Colab's Terms of Service first.** Before the node can create runtimes, the Google account you sign in with must have opened [colab.research.google.com](https://colab.research.google.com/) in a browser at least once and accepted the Colab Terms of Service. Signing in through the node does not do this. Until you accept them, every allocation fails with an error such as `Backend returned HTTP 503 while allocating H100`, which reads like a capacity shortage. The same 503 is also what Colab returns when it really has no free accelerator of that type, or when your plan does not include it (H100 in particular). If it persists after you have accepted the terms, try another accelerator such as `L4` or `A100`, or run `colab new --gpu L4` in a terminal to see whether allocation works outside ComfyUI. The terms requirement applies to new Colab accounts and to accounts that have just gained a paid plan.

Colab only accepts `ed25519` and `ecdsa` SSH keys. If you have neither in `~/.ssh`, Login also creates a dedicated ed25519 key in the same private directory and uses it for Colab.

Colab runtimes cannot run Docker, so they do not use the SSH/Vast worker image. The first time a workflow lands on a fresh runtime, the controller installs ComfyUI's pinned support packages with `uv`, uploads the same extension and ComfyUI sources the worker image contains, and starts the worker under a small supervisor; the setup progress streams to the Configurator panel. By default the worker reuses Colab's preinstalled CUDA build of PyTorch, which matches the runtime's NVIDIA driver and keeps setup to a minute or two. The advanced `torch_source = pinned` option instead installs the exact PyTorch build that Modal and Vast.ai workers use into a Python 3.13 virtual environment. Installed dependencies and sources are fingerprinted on the runtime, so a reused runtime only re-uploads sources when the extension changed.

Cost-aware placement prices a Colab runtime as compute units per hour × USD per compute unit. Google does not publish per-GPU rates; the defaults are recent user measurements (about 1.2 units/hour for T4, 1.9 for L4, 5.4 for A100, 10 for G4, and 18 for H100) at $9.99 per 100 units. Override them with the advanced `compute_units_per_hour` field (use the rate `colab usage` reports) and `usd_per_compute_unit`. Set the unit price to `0` when your subscription's units are already paid for, which makes Colab the cheapest compatible choice. Until a pool has a warm runtime, the planner adds a four-minute cold-start penalty.

Runtimes are reused across prompts. A background reaper stops a runtime once it has been idle past the configured retention (30 minutes by default), and forgets runtimes Colab reclaimed on its own. Colab reclaims runtimes that show no kernel activity, and SSH traffic does not count, so while a runtime is retained the reaper also runs a no-op `colab exec` every 15 minutes. A runtime counts as busy while a prompt uploads its models and custom nodes to it, so a slow upload cannot let it idle out; the retention clock restarts once the upload finishes. If prompts wait in the ComfyUI queue between preparation and execution for longer than the retention, raise it. Runtime names start with `comfy-`, appear in `colab sessions`, and can always be stopped by hand with `colab stop -s <name>`. The registry of managed runtimes lives in `<ComfyUI user directory>/comfyui-modal/colab-leases.json`; it contains no credentials.

Cancelling a prompt stops Colab preparation straight away, wherever it is. That covers waiting behind another prompt for the same slot, a `colab new` that is still waiting for Google to assign a GPU (which can take several minutes when an accelerator is scarce), dependency installation, source upload and worker startup. A runtime that was being created for the cancelled prompt is released, including one Google may already have assigned. A warm runtime that was only being reused stays available for the next prompt.

Colab limits how many SSH sessions may be open to one runtime. Every command to a runtime therefore shares one multiplexed OpenSSH connection (`ControlMaster`) through a single `colab ssh --proxy-mode` bridge.

### Cost- And Capability-Aware Scheduling

Before comparing costs, the planner resolves the model files referenced by each remote component and derives conservative memory floors: the largest resident model plus LoRA/adapter/ControlNet weights, a weight-overhead margin, and a fixed reserve for activations and runtime state. Candidates are checked against live free VRAM and RAM where a probe reports them, so an undersized host is rejected before any model upload. When an earlier ComfyUI prompt already owns a configured SSH host, a later queued prompt is admitted against that host's real total capacity rather than its transient free memory; prompt-level execution serialization ensures the earlier workflow releases the capacity first. If a persistent managed SSH worker is idle but still holds model memory from an earlier process, the planner safely recycles that owned worker and re-probes the host before admission. Unrelated GPU use receives no such exemption. Enabled SSH hosts are re-probed immediately before every placement decision, and an unreachable host is simply excluded, letting another provider serve as the fallback under automatic policy.

Provider boundaries are retained when values can be serialized between workers. When a `MODEL`, `CLIP`, `VAE`, `NOISE`, or `SAMPLER` producer is safely reproducible from loader or literal inputs, the planner replicates that dependency on the downstream worker instead of transferring the in-memory object or forcing unrelated phases onto the same provider. Non-reproducible runtime objects remain hard co-location constraints, and the strictest required provider applies to their complete component.

Completed components record execution timings per environment and workload signature. The planner uses the median of past runs to predict total cost, so a faster but more expensive GPU can win when its predicted total is lower; until history exists, it uses a conservative 60-second estimate.

## Using It In ComfyUI

### Marking Nodes For Remote Execution

Build the workflow normally — Modal-Sync does not replace standard nodes; it adds remote execution controls to the existing graph. Good remote candidates consume large model files, perform expensive tensor work, and exchange values that can cross the local/remote boundary.

1. Enable `REMOTE` on each node that should belong to the remote region.
2. Confirm the node shows the blue remote-execution border.
3. Queue the workflow using ComfyUI's normal queue action.

The teal switch sits at the right of the title bar. On narrow nodes the label disappears. Adding inputs leaves the switch in place. Workflows saved with the old `Run Remotely` or `Run on Modal` widget keep their setting.

The switch stores `properties.is_modal_remote = true` in workflow metadata; the graph itself is only rewritten when the prompt is queued.

Turning on a subgraph node's own `REMOTE` toggle immediately turns it on for every eligible node inside that subgraph, including nested subgraphs. Afterwards you can turn individual inner nodes back off. Turning the subgraph's toggle off leaves the inner toggles as they are.

Preview-only nodes always run locally and have no `REMOTE` toggle: `Remote Progressive Preview`, `Preview Image`, `Preview Mask`, `Preview Audio`, `Preview as Text`, and the 3D, splat and point-cloud previews. They stay local even inside a remote-toggled subgraph, and a stale `is_modal_remote` flag saved on one of them is ignored. The scalar primitive constants (`Primitive String`, `Primitive String (Multiline)`, `Int`, `Float` and `Boolean`) follow the same rule: they take no linked inputs, so their values simply cross into the remote component instead of each occupying a container.

The node context menu includes a `Modal` submenu for bulk operations: a `GPU` submenu for the workflow's Modal GPU target, `Enable on Upstream Nodes` (which asks the backend which upstream nodes must join the remote region to keep the boundary transportable), and `Enable`/`Disable All Nodes`.

### Canvas State

Remote state is shown directly on the canvas, in both the legacy LiteGraph renderer and the Nodes 2.0 renderer:

- blue border: marked remote, idle
- orange pulsing border: queue-time setup or upload work
- yellow pulsing border: dispatched and waiting for remote execution feedback
- pulsing green border: ready and waiting
- pulsing purple border: executing remotely
- steady green border: finished for the current run
- red border: queue-time or execution failure
- neutral `!` badge on a local node: the planner found a remote → local → remote path through it, which may force extra component splits and transfers
- numbered badge: remote component assignment for the current prompt

The pulsing borders animate only in the legacy renderer. Nodes 2.0 draws the whole graph as one transformed DOM layer, where changing a node's style repaints every node, so there the same colors are drawn without the pulse. They are redrawn only when a node's state changes.

Subgraph containers inherit a derived summary decoration (marked with a `Σ` badge) whenever any nested descendant runs remotely, using the most operationally important descendant state for the border color.

Active remote nodes show a small progress panel with a Modal, SSH terminal, or Vast.ai icon beside every bar, per-bar `it/s` rates, human-readable `B/s` through `TB/s` transfer rates for file downloads, and `tok/s`, token counts, and TTFT for LLM nodes. LLM preparation is reported on the actual LLM node—not the remote component's representative node—with distinct metadata inspection, snapshot lookup, concurrent-download wait, download preparation, transfer, cached, and ready states. When a prompt is scheduled across more than one remote environment, the panel also names where each component is running — the Modal container id or the SSH host name. Preview images and UI payloads from remote nodes stream back into the local session while the component is still running, and progress state is reconciled against queue history when the browser regains focus so cancelled prompts do not leave stale bars behind.

Remote planning and capacity acquisition count as active queue work even though they happen before the rewritten prompt enters ComfyUI's native execution queue. During Vast startup, the canvas receives readable updates for rental, worker-image download, SSH readiness, and runtime initialization. A provider-side terminal image-pull failure is reported immediately rather than appearing as an empty queue until the startup timeout expires. A rental that never produces an SSH-usable worker is marked unusable and destroyed after the bounded initialization wait so a later workflow cannot silently reuse it.

Queue-time preparation appears in ComfyUI's queue through the server-side preparation bridge, including the native job metadata required by the queue panel, while the Configurator panel and global status pill show its detailed phase. The frontend acknowledges the prompt immediately so ComfyUI owns a visible, cancellable job while remote capacity is still starting; ComfyUI's standard Jobs cancellation also signals the prompt's preparation task. Preparation deliberately does not emit fake native node-execution events: doing so starts ComfyUI's execution watchdog, which can incorrectly mark a node as stalled or failed during a healthy multi-minute asset download. A preparation failure remains a queue/setup error with its original message rather than being recast as a node execution crash.

While a Modal workflow is active, the global status pill lists this instance's active containers, an estimated accumulated GPU cost with the current burn rate (based on Modal's published GPU prices; excludes CPU, memory, storage, credits, and reservations), and — where the workspace plan allows billing-report access — Modal's actual metered app cost at hourly resolution.

Cancelling a local prompt propagates a targeted interrupt to the active remote work. If the back-end is slow to observe it, the local prompt is released after a grace period while remote cleanup continues. Modal cannot withdraw a streaming call that is still waiting for a GPU, so each Modal worker checks the interrupt flag before it starts a request. A request that was cancelled while queued is skipped before any volume reload or model loading, and the container stays up to run the next request instead of going back into the GPU queue.

### Remote Execution Configurator Panel

For workflows that use a **Remote Execution Configurator**, the node itself is the main planning surface.

- **Execution plan.** The scheduler result streams to the panel as soon as planning finishes, before any Vast rental or SSH-readiness wait. The plan has one section per concrete target, listing its components and the best-known machine type, GPU/HBM or VRAM capacity, system RAM, predicted completion time, and predicted cost. Modal system RAM is shown as provider-managed because Modal assigns it dynamically. Configuration names and selected targets stay visible even if capacity never becomes ready.
- **GPU time.** While a prompt runs, the panel shows how long Modal GPUs were busy on it and the estimated cost of that time at list prices. Busy time is split into time spent running nodes, setup before the first node (restoring session values, downloading inputs), and returning results after the last node; time spent waiting for a container appears separately. The costliest nodes are listed with their share of the total and how many items ran them, for example `KSampler #116 · 8m 20s · 66% · ×12`. Each figure comes from the worker's `executing` events: a node is charged for the time until the next node starts. Idle containers kept warm between prompts are not included. The same totals are written to the ComfyUI log after every remote call.
- **Persistence.** The browser keeps the plan across late node-panel mounts, a full page refresh, tab refocus, queue failure, and extension reloads, and removes any orphaned earlier panel before remounting. The panel follows the node's width as it is resized, including shrinking in narrow layouts.
- **Managed capacity.** Every lease or container this installation owns is listed, including idle leftovers from earlier workflows, with provider, resource ID, lifecycle state, activity, GPU/RAM, and hourly price where available. The list refreshes itself every 5 seconds while a workflow is preparing or running and every 30 seconds while idle resources remain listed, so containers from an earlier run disappear as they scale down and a new run's containers appear without a click; it stops polling once nothing is running and nothing is listed. **Reload** refreshes the list immediately. Each Vast lease or Modal container has a **KILL** button with confirmation. The server revalidates ownership first, and killing active capacity is allowed because the confirmation warns that its workflow will fail. A successful Vast kill clears the whole retained plan, because its scheduling assumptions no longer hold, and late events from that prompt cannot restore it. These controls receive pointer events inside ComfyUI's otherwise click-through canvas overlay, show pressed and loading feedback, and do not drag the node.
- **Storage.** Connected storage backends are summarized beneath the plan, not shown as scheduler targets. An R2 summary shows the bucket, current storage use and object count, jurisdiction, cache policy, and optional key prefix, but never credentials. Usage is read with the bucket-scoped S3 credential and cached for five minutes; the storage **Reload** button bypasses that cache without queueing a workflow. On macOS, an R2 read rejected with `errSecInteractionNotAllowed` shows an orange **Unlock Keychain** button at the bottom-left. It asks the system `security` tool to show its own login-keychain dialog, so no password passes through ComfyUI or a command argument, then retries the R2 refresh and hides itself once access is restored.
- **Per-environment progress.** Each selected environment has its own status and progress lane, so parallel Vast, Modal, and self-hosted updates cannot overwrite each other. Once a newer prompt owns the panel, late events from an older prompt stay isolated. Planned environments start in a waiting state. A planned Vast configuration that resolves to a concrete lease is promoted in place instead of appearing twice. Vast lanes report rental, worker-image download, initialization, and asset preparation before becoming ready. SSH lanes separate completed asset sync from worker readiness and stream the runtime check, image build, container start, and health wait. They report ready only after the worker socket answers with the expected fingerprint. A bounded controller pool prepares custom nodes and prompt assets concurrently across environments, while keeping component order and request-cache reuse within each environment.
- **Failures and reconciliation.** A prompt-wide failure ends every environment lane and clears its meter, including after a later plan render or remount. Live preparation and execution status share one durable event stream. Queue-history reconciliation reads the prompt's actual terminal result, so the Configurator keeps a failure or interruption and replaces stale submission text once the prompt has stopped.

Legacy workflows without a configurator use the global status pill instead.

### Batched And Mapped Workflows

A remote component normally runs once: every input crosses to the worker whole, the nodes run, and the outputs come back. `Modal Map Input` changes that for the input it sits on. It tells the planner to treat that input as a list of items and to run the remote work once per item, on as many workers as the configuration allows. A `Modal Input Channel` ties several `Modal Map Input` nodes together so that their lists are consumed in step.

The workflow below uses both. It sends 4 seeds and 3 prompts into a two-stage `KSampler` cascade as 12 separate items and shows each item in a `Remote Progressive Preview` as it finishes. The [walk-through](#example-seed-and-prompt-variations-with-progressive-preview) further down explains every node in it.

![Twelve mapped seed and prompt variations filling two Remote Progressive Preview nodes](docs/images/modal-map-progressive-preview.png)

*The preview images in this screenshot are placeholders, not model output. Stage 1 has received all 12 items; stage 2 has received 7 of 12, in completion order.*

#### How Modal Map Input works

`Modal Map Input` (category `Modal`) has one `value` input, one `value` output and an optional `channel` input. At run time it passes its value through unchanged. Its effect is at queue time: it marks the link it sits on as the place where the work fans out. In this section it is called a *marker*.

**Where to put it.** Wire the marker into the link that carries the values you want to vary, between the node that produces them and the remote node that consumes them. In the screenshot, the seed list reaches the samplers through one marker and the prompt list reaches the text encoder through another. The marker itself can stay local.

**What counts as an item.** The planner splits the marked value like this:

| Marked value | Items |
| --- | --- |
| A list, such as the output of `Create List` | one per list entry |
| An `IMAGE` batch, or any other batched tensor | one per entry along dimension 0 |
| A `LATENT` batch | one per latent in the batch |
| A single number, string or boolean | one item |

**What happens at queue time.** The planner finds the remote component that the marker feeds and turns it into mapped work:

1. The marked value is split into items.
2. Each item becomes its own remote call. The call runs the whole remote chain downstream of the marker, from the first node that uses the item to the last remote save.
3. Every other input of the component is sent whole to every call. In the screenshot, all 12 items share the same negative prompt and the same sampler settings.
4. Remote work that does not depend on the marked value runs once and is shared. The model, CLIP and VAE loaders in the screenshot load once, not 12 times.
5. Workers take the next item as soon as they are free. A container that is slow to start delays only the items it runs, never the others.
6. The outputs are put back together in item order, whatever order the items finished in. Image and latent results are concatenated into one batch when their shapes match. Otherwise they come back as an ordered list, and downstream nodes run once per item.

**How many items run at once.** The `instance_count` of the assigned [configuration](#instance-count) controls how many machines work on the mapped list in parallel:

- **Modal**: `instance_count` caps the number of Modal containers, and `COMFY_MODAL_MAX_INFLIGHT_CALLS` (default `4`) caps the calls dispatched at once.
- **Google Colab and Vast.ai**: queue-time planning acquires up to `min(instance_count, item_count)` distinct runtimes (or `instance_count` when the item count is not known until execution), prepares assets on all of them concurrently, seeds any static phase on each runtime, and dispatches items across them in parallel.
- If Colab refuses some of the runtimes (for example because the account has reached its limit on concurrent GPU sessions), the list component carries on with however many it did get, and the log records Colab's reason for each refusal. It fails only if Colab grants none.
- A list component's run-once part (for example its model loaders) runs on every one of those runtimes, so each runtime's items find its results locally.
- When a Colab or Vast.ai list component runs on more than one runtime, values it exchanges with other remote components pass through ComfyUI instead of staying on one runtime, because the other runtimes could not read them there.
- **SSH**: each **SSH Configuration** targets a single host, so mapped items run sequentially on that host.

The remaining items wait their turn.

**One marker per component, unless they share a channel.** A remote component accepts a single marker on its own. Two markers that feed the same component and are not on a channel are rejected at queue time, because the planner cannot tell how their items should be paired. A channel answers that question.

**Other back-ends.** Markers work on SSH, Vast.ai, and Google Colab targets as well as Modal. See [Self-Hosted SSH Hosts](#self-hosted-ssh-hosts).

#### Zipping several inputs with a Modal Input Channel

One marker varies one input. Often two inputs must vary together: prompt 1 with seed 1, prompt 2 with seed 2, and so on. A `Modal Input Channel` declares that pairing.

`Modal Input Channel` (category `Modal`) has no data inputs. It has an optional `name` widget and one `channel` output. Connect that output to the `channel` input of every marker that belongs together:

```
Modal Input Channel (name: portraits) ──┬─────────────┐
                                        ▼             ▼
seed list   ──► Modal Map Input ──► KSampler.seed
prompt list ──► Modal Map Input ──► CLIPTextEncode.text
```

The markers on one channel then act as a single mapped input with several fields. They map the same remote component together, and item *i* receives entry *i* of every marker's list. This is a zip, the same pairing as rows in a table:

| Item | Seed marker | Prompt marker |
| --- | --- | --- |
| 1 | seed 1 | prompt 1 |
| 2 | seed 2 | prompt 2 |
| 3 | seed 3 | prompt 3 |

The rules:

- **Equal lengths.** Every list on a channel must have the same number of items. Three seeds and three prompts give three items, not nine.
- **A single item is shared.** A marker whose value has exactly one item gives that item to every row. One prompt and eight seeds give eight items that all use the prompt.
- **Mismatches are reported, not guessed.** If two lists have different lengths, and neither has one item, the run stops with an error that names each marker and its item count.
- **Other lists apply to every item.** A list that reaches the mapped work without a marker is not zipped with the channel. Each mapped item runs once per entry of that list. For example, 16 prompt-and-seed items and a list of 2 `MODEL`s produce 32 runs: item 1 with model A, item 1 with model B, item 2 with model A, and so on. Outputs come back in that order.
- **The name is a label.** The channel's `name` is shared by its markers and appears in logs and errors, for example `Modal Map Input 12 on "portraits" (channel 7)`. It has no other effect, and it can be left empty.
- **One channel per component.** All markers that feed one remote component must be on the same channel.
- **The channel carries no data.** It only steers planning. It is removed before the prompt runs and never crosses the remote boundary, so it costs nothing at run time.

#### Running every combination

A channel zips; it does not multiply. To run every combination of two lists, make both lists as long as the number of combinations before they reach their markers.

The screenshot does this for 4 seeds and 3 prompts with core `Create List` nodes. `Create List` flattens any list wired into it, so wiring the 4-seed list into a second `Create List` three times gives 12 seeds, and wiring the 3-prompt list in four times gives 12 prompts:

| Item | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed | 1 | 2 | 3 | 4 | 1 | 2 | 3 | 4 | 1 | 2 | 3 | 4 |
| Prompt | 1 | 2 | 3 | 1 | 2 | 3 | 1 | 2 | 3 | 1 | 2 | 3 |

Each of the 12 seed and prompt pairs appears exactly once. This works because 4 and 3 share no common factor. Lists whose lengths do share one, such as 4 and 2, would repeat some pairs and miss others under this wiring. For those, repeat each entry of one list in blocks instead (1, 1, 2, 2, …).

#### Example: Seed And Prompt Variations With Progressive Preview

[`examples/Mapped Variations Progressive Preview.json`](examples/Mapped%20Variations%20Progressive%20Preview.json) is the workflow in the screenshot at the top of this section. Drag the file onto the canvas and pick your own models; the model names in it are placeholders.

From left to right:

1. **Variation lists (local).** Four `Int` seeds and three `Text (Multiline)` prompts each go into a `Create List` node.
2. **Every combination (local).** A second `Create List` repeats the seed list 3 times and the prompt list 4 times, as described [above](#running-every-combination). Both lists now have 12 items.
3. **Channel and markers (local).** Each list passes through its own `Modal Map Input`. Both markers take their `channel` input from one `Modal Input Channel` named `variations`, so item *i* gets seed *i* and prompt *i* of the 12-item lists. The seed marker feeds the `seed` input of both samplers and the prompt marker feeds the positive `CLIP Text Encode`, so both stages of an item use the same seed and prompt.
4. **Remote region.** The loaders, both text encoders, the empty latent, both samplers, the latent upscale and both `VAE Decode` nodes have **REMOTE** enabled. Stage 1 samples at 768 × 768. Its latent is upscaled 1.5× and refined by stage 2 at 0.45 denoise. The loaders and the negative prompt are shared by all 12 items.
5. **Progressive previews (local).** One `Remote Progressive Preview` reads the stage 1 decode and another reads the stage 2 decode. Each shows 12 empty slots when the run starts and fills a slot as soon as that item's image is ready.
6. **Capacity.** The `Modal Configuration` allows 4 containers, so up to 4 items run at once.

To pair the lists one to one instead (4 seeds with 4 prompts, 4 images), give them the same length and wire each first `Create List` straight into its marker.

#### Watching mapped items and reading their results

Each item runs its whole remote chain in one call, so its intermediate results exist only on the worker until the item is done. Local nodes that read those results, such as `PreviewImage`, `MaskPreview` or image comparisons, run once all the mapped work has finished, because ComfyUI hands a node its input only when every item is available. Use [`Remote Progressive Preview`](#remote-progressive-preview) to see items as they finish.

A chain still splits where a local node feeds its output back into later remote nodes. That local node needs every item before the chain can continue, so the items wait for each other at that point.

Mapped progress is summarized on the global status pill and on a representative node, with counts such as `3/16`.

#### Batches and lists without a marker

Ordinary components without `Modal Map Input` preserve ComfyUI's normal zipped-batch behavior at the remote boundary. Semantic batches destined for aggregate consumers, such as `CreateVideo.images` and Viggle Remake's `RemakeConditioning.source`, stay intact instead of being split per item. Lists of complete clips, including mapped outputs and multi-item phase bridges, still map once per clip.

ComfyUI-native lists made inside a remote component (for example several `UNETLoader` models joined by `Create List` into one sampler chain) keep working when the component is split into ordered phases. Each phase-bridge output that holds several list items records its item count, and the next phase fans out once per item, as if a `Modal Map Input` were in place.

### Remote Progressive Preview

`Remote Progressive Preview` (category `Modal`) is a drop-in replacement for `PreviewImage` on the output of remote work. Connect it directly to a remote output and keep it local. It accepts `IMAGE`, `MASK`, `AUDIO` and `STRING` outputs and previews each item by what it contains:

| Item | Slot shows | Enlarged view | Toolbar |
| --- | --- | --- | --- |
| Image | thumbnail | full image | open, save, copy |
| Mask | grayscale thumbnail, like `MaskPreview` | full mask | open, save, copy |
| Audio | ♪ | audio player | open, save |
| Text, numbers | start of the text | scrollable, selectable text | save as `.txt`, copy |

A 3-D tensor whose type is unknown (a local value) is treated as a single image frame when its last dimension is 3 or 4, and as a mask batch otherwise. Streamed remote values carry their type, so a mask is never mistaken for an image there.

- When a mapped component starts, the node shows one empty slot per item.
- As each remote item finishes, its result is streamed straight to the host and fills that item's slot. Slots fill in completion order, not item order. This does not wait for ComfyUI's scheduler, which only hands a node its input after every item has finished.
- When ComfyUI finally runs the node, it reuses the results it already received instead of downloading them again. The final results fill the same grid, which remains the node's only display; ComfyUI's own image preview is not drawn below it. Images still appear in the queue and history.
- Click any slot to enlarge it to fill the node. Use the ‹ › buttons or the ← → keys to move between items; navigation wraps around. Press Esc, click outside the text or player, or use ✕ to return to the grid. An enlarged slot that is still waiting shows its result as soon as it arrives.
- The grid fits the node: resize the node and the slots grow or shrink so every item stays visible, in as many columns as make them largest. Cells take the shape of the first image, so portrait results get portrait cells. When there are too many items for the space, cells stop shrinking at 32 px and the grid scrolls.
- Slots that arrive while the node is scrolled off-screen, or while the browser tab is in the background, are repainted when the node comes back into view.
- If you switch to another tab during a run, the node catches up when you come back. The host keeps every slot it has sent for each preview node, separate from the run's progress events, and the browser restores all of them on refocus. An enlarged item stays open.
- Copy and save work as on `PreviewImage`. The node's right-click menu offers **Open Image**, **Copy Image** and **Save Image** for the enlarged image, or for the last slot under the pointer in the grid. The enlarged view also has ↗ open, ⤓ save and ⧉ copy buttons. Copying uses the browser clipboard, which needs a secure context (`localhost` or HTTPS).

Use it in place of `PreviewImage` when the same remote output also feeds later remote nodes. That output stays in remote session storage, and the progressive node handles the session references itself, so no separate local download step is added. Only a slot that was never streamed is downloaded at the end. On SSH and Vast.ai back-ends, the host cannot read remote session storage, so the final value is delivered through ComfyUI as usual. Streamed slots still fill in progressively there.

A non-mapped remote component fills a single slot when it finishes. The node must be wired directly to the remote output; slots are not streamed through intermediate local nodes.

The [mapped variations example](#example-seed-and-prompt-variations-with-progressive-preview) uses two of these nodes to watch both stages of a sampler cascade.

## LLM Nodes

### Modal LLM

`Modal LLM` is a multimodal language-model node with two execution targets, controlled by the standard node toggle:

- **Toggle off** — run locally on Apple Silicon via MLX. Intended for MacBooks whose unified memory can hold an LLM while heavier image or video nodes run remotely. The `local_mlx_engine` control defaults to `auto` (text-only registered targets use `mlx-dspark` with speculative decoding; image/video requests use MLX-VLM).
- **Toggle on** — run inside the same remote GPU worker as the surrounding remote component.

The node accepts a prompt and optional system prompt, an `IMAGE` batch, one native ComfyUI `VIDEO` (uniformly sampled into timestamped frames), UTF-8 text or text-based PDF files, a per-request reasoning toggle, and bounded generation/sampling/memory controls. It returns three strings: the final `response`, compact `metadata_json`, and a separate `reasoning` channel.

Enter either a curated profile name from [`llm_profiles.json`](llm_profiles.json) or a Hugging Face `owner/model` ID directly (use `owner/model@revision` to pin a branch, tag, or commit). Each target inspects the model's metadata and compatibility before downloading weights, pins the exact commit, and reuses the completed snapshot on later runs. Unknown or target-incompatible architectures fail inspection before any weight download. Public models need no token; for gated models, set `HF_TOKEN` in ComfyUI's environment (local), in the Modal secret collection (Modal), or in the host's Docker env file (SSH).

**GGUF exception:** do not enter the raw Hugging Face repository ID for a GGUF model. Raw `owner/model` values use the Transformers-compatible resolver, which requires `config.json` and safetensors; GGUF repositories normally provide neither. Select a curated GGUF profile instead so Modal-Sync knows the exact `.gguf` weight, optional multimodal projector, tokenizer source, and `llama.cpp` backend. For example, use `huihui-qwen3.8-27b-abliterated-q2-k-gguf`, not `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`.

Apple-local inference requires macOS on Apple Silicon and the optional pinned runtime in the ComfyUI Python environment:

```bash
uv pip install --python <comfyui-venv>/bin/python \
  "mlx-vlm==0.6.15" "mlx-dspark==0.13.1" "psutil>=7,<8" \
  "huggingface-hub==1.28.0" "hf-xet==1.6.0"
```

Local snapshots are stored under `<ComfyUI models>/modal_llm`; set `COMFY_MODAL_LOCAL_LLM_STORAGE_ROOT` to relocate them.

Loaded models are cached in a per-target LRU and reused across executions. Before a cold load, the manager asks ComfyUI to release idle managed models, evicts older resident LLMs if needed, and enforces a free-memory reserve (`local_reserve_free_memory_gb` for macOS unified memory, `reserve_free_vram_gb` for remote GPUs). On Modal, vLLM-backed profiles default to eager mode for a container's first workflow and are promoted to throughput mode — backed by a persistent compilation cache — when the container serves a second one; pin either behavior with `COMFY_MODAL_LLM_VLLM_EXECUTION_MODE`.

Model staging is deliberately kept off billed GPU time: weights are downloaded by a CPU-only stager (Modal) or inside the persistent worker (SSH) before the GPU allocation begins, and the planner applies each model's VRAM/RAM floors before placement so a too-small GPU cannot win cost ranking for a checkpoint it cannot load. The planner's already validated, credential-free model profile travels with the execution payload, so the worker reports **Using planner-resolved metadata** instead of repeating Hugging Face inspection. Before downloading, the stager checks that the missing artifacts fit while retaining a free-disk reserve. Snapshot leases carry a host, PID, process-start identity, and heartbeat; a dead same-host owner is reclaimed immediately, while a live download cannot lose its lease merely because it runs for a long time. Cancelling a Vast or SSH staging phase targets that exact owner process without recycling the whole worker, and every provider aborts a staging stream that produces no progress within the configured deadline.

### Modal Endpoint Chat

`Modal Endpoint Chat` is a separate node for Modal's hosted-model endpoints, laid out like ComfyUI's built-in `OpenAI ChatGPT` node: a prompt, an optional `IMAGE` batch, and optional files from `OpenAI ChatGPT Input Files`. Point it at a Modal Direct endpoint:

```text
https://your-workspace--your-endpoint.us-west.modal.direct
```

The node calls the endpoint's OpenAI-compatible `/v1/chat/completions` API. Enter a model ID, or leave it blank to use the first ID advertised by `/v1/models`. Because Modal endpoints scale to zero, an empty 503 during cold start is retried with bounded backoff until the node's `timeout_seconds` deadline.

Authentication is resolved in this order:

1. `MODAL_KEY` and `MODAL_SECRET` from the ComfyUI process environment — proxy-token values with `wk-`/`ws-` prefixes, not `ak-`/`as-` API credentials.
2. A previously saved pair in the operating-system credential vault under the `ComfyUI Modal-Sync` service.
3. A new pair created with `modal workspace proxy-tokens create --json` (requires an authenticated Modal CLI).

Automatically created tokens go directly to the OS vault (Keychain on macOS, the native `keyring` backend elsewhere) and are never written into the workflow, settings, or logs. In RBAC-enabled workspaces, vault-backed tokens are authorized for the node's `environment` setting (default `main`) before use. A headless installation without a secure keyring must supply both environment variables instead.

For credential safety, the node accepts only HTTPS `modal.direct` origins, refuses redirects, and has no `REMOTE` toggle of its own.

## Asset And Custom Node Sync

The sync engine looks for node inputs that resolve to model files ending in `.safetensors`, `.ckpt`, `.gguf`, `.pt`, or `.vae`. Absolute paths and model names resolvable through ComfyUI's `folder_paths` both work; arbitrary unresolved strings do not sync, and a remote-marked node depending on an unresolvable model filename fails at queue time rather than sending a broken remote request.

Linked model inputs are resolved at dispatch, after local nodes have produced their values. A custom filename producer can connect directly to a remote loader or pass a list through **Modal Map Input**. Use filenames relative to the loader’s ComfyUI model directory, including any subfolders. For example, a list feeding `UNETLoader.unet_name` is resolved under `diffusion_models`. The worker receives the original names and a manifest for the selected files. Missing model files stop dispatch to that worker.

This works for recognized loader inputs including checkpoints, diffusion models, LoRAs, VAEs, text encoders, CLIP vision, ControlNet and upscale models. Arbitrary text, absolute paths supplied at runtime, and filenames generated entirely inside the remote graph are outside this discovery step. Use **Synchronize Folder** for dependencies that the controller cannot see.

Assets are content-addressed and uploaded once: repeated references across nodes and components share one hash and upload decision, and unchanged files are skipped on later runs. In local mode, a local mirror stands in for remote storage.

For Vast.ai, a single-file model can instead be downloaded directly from Hugging Face over the rented instance's data-center connection. This is automatic for models installed through ComfyUI Manager, files or symlinks in the standard Hugging Face cache, Hugging Face Git checkouts, browser downloads that retain their source URL, and safetensors that embed an official Hub source URL. These sources are treated only as candidates: Modal-Sync resolves the revision to an exact 40-character commit and requires the Hub's LFS/Xet SHA-256 and size to match the local bytes before persisting the learned mapping below `<ComfyUI user directory>/comfyui-modal/huggingface-assets.json`.

Future Vast cache misses use `huggingface_hub` with `hf-xet` and high-performance mode inside the worker, verify the downloaded size and SHA-256 again, then atomically publish the file under the same content-addressed `/storage/assets/...` path used by ordinary sync. The configurator panel reports both automatic source identification and the Hugging Face download while preparation is active. Because Hugging Face does not provide a global reverse lookup from an arbitrary digest to every repository path, an originless file simply falls back to the normal streamed SSH upload. No user action is required.

The `scripts/register_huggingface_asset.py` utility remains available as a diagnostic override for a file whose installation metadata was removed. It is not part of normal model installation or workflow use.

Public files need no token. For private or gated files, set `HF_TOKEN` in the local ComfyUI process. Modal-Sync uses it for metadata verification and sends it only through the protected SSH standard input of the transient materializer; it is not stored in the workflow, registry, Vast launch environment, command arguments, or logs. If Hugging Face is unavailable, authorization fails, or verification rejects the downloaded bytes, preparation reports the fallback and streams the local file through SSH without buffering the complete model in ComfyUI memory.

The worker-side materializer is part of the versioned runtime source. Rebuild and publish the SSH/Vast worker image after upgrading before expecting an already configured Vast deployment to use this path.

Custom-node sync is enabled by default in remote mode. When enabled, Modal-Sync packages `custom_nodes/` as content-addressed code archives per package, with package-owned model artifacts (`.pth`, `.safetensors`, `.gguf`, `.onnx`) stored separately so a code edit never re-uploads a multi-gigabyte model. Top-level symlinked custom-node directories are included in both content hashes and package archives under their logical package names; nested directory symlinks are followed only when they resolve inside that package's resolved root, ancestor cycles are skipped, and separate aliases remain separate packages. Changes are detected on the next custom-node scan (normally after restarting ComfyUI), including when a linked target is edited or retargeted. Nested virtual environments, caches, compiled artifacts, and logs are excluded. When a synced package has a `requirements.txt`, those requirements are folded into the worker image build (with `-r` includes followed; pip options and constraints ignored).

### Synchronizing Extra Folders

Nodes can declare files for automatic synchronization with a static `MODAL_SYNC_FILES(inputs)` method. It returns a mapping from ComfyUI-relative destinations under `models/` to local `Path` objects. Resolve selections from a trusted catalog, never from arbitrary prompt paths. For example, Skoogeer Text Overlay can send its selected font collection without a Synchronize Folder node. Only use fonts you may copy to the remote environment.

Some custom nodes open files directly from a folder of their own, such as `models/Nudenet`, instead of taking a model filename as an input. Prompt-driven sync cannot see those files. For such nodes, add a **Synchronize Folder** node, set `folder_path` to the folder relative to the local ComfyUI folder (for example `models/Nudenet`), and connect its output to a `configuration_N` input of the **Remote Execution Configurator**.

At queue time every file beneath that folder (excluding dot-files and dot-folders) is uploaded through the same content-addressed sync, so unchanged files are never re-uploaded. Before each remote execution, the worker links every file to the same relative path inside its ComfyUI folder, for example `/root/comfyui_src/models/Nudenet/nudenet.onnx`. An existing regular file at that path in the worker image is left untouched. Absolute paths, `~`, and `..` segments are rejected, and a folder that does not exist fails the queue request with a validation error.

### Optional Cloudflare R2 Backing Cache

Vast.ai and self-hosted SSH environments can optionally share a Cloudflare R2 bucket as a content-addressed backing cache. On a local sync-index miss, Modal-Sync first adopts an existing file from persistent worker storage, then prefers a verified Hugging Face origin when one is known, then checks R2 by SHA-256 and exact byte size. An R2 hit is downloaded directly over the worker's data-center connection, verified again, and atomically published into `/storage`; an R2 failure falls back to the existing local-to-worker SSH upload.

New local or Hugging Face transfers are written back to R2 through a deduplicated two-worker idle queue. Cache work never delays prompt preparation: it waits until no remote workflow is preparing, queued, or running, and a newly submitted workflow preempts and requeues any active cache transfer. Indexed worker-storage hits are also checked for write-back, which lets enabling R2 later or retrying after a transient failure backfill existing assets without another controller-to-worker upload. Indexed custom-node traversal and packaging use the same idle queue rather than delaying the current workflow. Select `off` for read-only use. Legacy `sync` settings are accepted but migrate to idle background behavior. The cache also covers custom-node archives, manifests, and package-owned model assets. A custom-node source-tree digest still selects its reusable archive path, while the archive's actual byte digest is the R2 object identity. Modal execution does not use R2 because its native persistent volume already supplies the fast shared layer.

Permanent R2 access credentials remain only in the local ComfyUI controller. Workers receive expiring, exact-object S3-compatible GET/PUT URLs through protected process standard input; URLs do not enter workflow data, Docker/SSH command arguments, launch environments, or logs. Before any asset transfer, the controller validates its bucket access and each Vast.ai or self-hosted SSH environment performs a read-only ranged GET against a random absent sentinel. The expected `404` proves that the worker's actual egress can use the token; a `403 AccessDenied` fails preparation immediately with a client-IP-filtering hint instead of discovering the policy problem during multi-gigabyte transfers. Downloads and uploads are SHA-256 and size verified rather than trusting an S3 ETag. Self-hosted SSH write-back ensures its fingerprinted runtime image exists before launching the Docker materializer. Transfer failures expose only a fixed category, numeric HTTP status, and bounded R2 error code; exception text and presigned request details remain suppressed. Files above the configured single-PUT threshold use multipart upload, which also avoids buffering model files in controller memory.

For a configured workflow, add **R2 Storage Configuration**, connect it to the same **Remote Execution Configurator** as the Vast.ai or SSH capacity nodes, choose the private bucket name, and select **Login to Cloudflare** directly on the R2 node. Login does not queue or execute the workflow. The browser uses Cloudflare Authorization Code + PKCE, and the controller creates or reuses the requested bucket. Cloudflare does not expose API-token creation to third-party OAuth clients, so the node then opens a secure credential-import dialog. Follow its link to **R2 > Manage R2 API Tokens**, create an **Object Read & Write** token restricted to the configured bucket, and paste the one-time **Access Key ID** and **Secret Access Key** values into the dialog. The controller verifies bucket access before storing the pair in the operating-system credential vault through `keyring`. The workflow contains only the account ID, bucket, jurisdiction, cache policy, and a random opaque credential reference.

Register one public Cloudflare OAuth client for the extension before using the Login button. Configure it for Authorization Code + PKCE, token endpoint authentication `none`, response type `code`, and the callback shown below. Do not create or distribute a client secret for the desktop client. In Cloudflare's friendly-name scope picker, enable **Account Settings Read** and **Workers R2 Storage Write**. Do not enable **openid** or **Access: Service Tokens Write**; neither is required for R2 provisioning, and Zero Trust service tokens are unrelated to R2 S3 credentials.

```bash
export COMFY_MODAL_CLOUDFLARE_OAUTH_CLIENT_ID='your-public-client-id'
# Register this exact callback, adjusting the loopback port when needed:
export COMFY_MODAL_CLOUDFLARE_OAUTH_REDIRECT_URI='http://127.0.0.1:8188/remote/storage/r2/oauth/callback'
# Defaults shown explicitly; these must match the scopes on the registered client:
export COMFY_MODAL_CLOUDFLARE_OAUTH_SCOPES='account-settings.read workers-r2.write'
```

When ComfyUI is opened through an HTTP loopback URL, the callback is derived automatically if the redirect variable is omitted. A remote, reverse-proxied, or HTTPS installation must set the registered redirect URI explicitly. When the OAuth grant contains more than one Cloudflare account, enter the desired 32-character account ID on the node and select Login again. R2 must already be activated for that account; Cloudflare's first-time checkout remains an interactive dashboard operation.

ComfyUI normally rejects all cross-site browser requests through its origin-only middleware. Cloudflare's redirect is necessarily cross-site, so the extension installs a narrow exception ahead of that guard for `GET /remote/storage/r2/oauth/callback` only. The callback remains protected by its random, single-use OAuth state and PKCE verifier; all other cross-site ComfyUI requests continue through the standard guard.

The environment-only configuration remains supported for legacy workflows and scripts. Create a private R2 bucket and an API token scoped to that bucket, then configure the ComfyUI process. Do not apply client-IP filtering to a token used for direct worker transfers unless every possible Vast.ai and SSH worker egress address is included: presigned requests are still evaluated under that token and otherwise fail from workers with `403 AccessDenied`. Transfer failures retain only a safe HTTP category, status, and bounded R2 error code such as `AccessDenied`, `ExpiredRequest`, or `SignatureDoesNotMatch`; response messages, object URLs, and signatures are discarded.

```bash
export COMFY_MODAL_R2_ENABLED=true
export COMFY_MODAL_R2_ACCOUNT_ID='0123456789abcdef0123456789abcdef'
export COMFY_MODAL_R2_BUCKET='comfy-model-cache'
export COMFY_MODAL_R2_ACCESS_KEY_ID='...'
export COMFY_MODAL_R2_SECRET_ACCESS_KEY='...'
```

The first ordinary cache miss populates R2 automatically. To seed known files or directories before renting a GPU, run:

```bash
uv run python scripts/prewarm_r2_cache.py /path/to/models /path/to/custom-file.safetensors
```

### Optional Google Cloud Storage Model Cache

A Google Cloud Storage bucket can serve as the shared model cache instead of Cloudflare R2. It is the natural choice with Google Colab: it needs no second login, because the Colab CLI's Google sign-in already carries the `cloud-platform` OAuth scope, and a Colab runtime downloads from a bucket over Google's own network instead of over SSH from your machine. Colab runtimes themselves keep nothing between sessions, so without a cache every new runtime re-uploads every model.

Add **Google Cloud Storage Configuration**, connect it to the same **Remote Execution Configurator** as your capacity nodes, and fill in the **project ID** and **bucket**. Both start empty. The bucket must already exist in that project, under the same Google account you signed in to Colab with; for Colab, a `US` multi-region Standard bucket avoids transfer charges to the runtimes:

```bash
gcloud storage buckets create gs://YOUR-BUCKET --project YOUR-PROJECT --location US
```

The cache behaves exactly like R2: on a miss the worker falls back to the normal upload, files new to the bucket are written back during idle time (**Cache policy** `async`, or `off` for read-only), and objects live under the content-addressed **key prefix** `comfy-modal-cache/v1/blobs/sha256/<sha256>`, so they never collide with anything else in the bucket. A configurator accepts one shared cache: R2 or Google Cloud Storage, not both. The cache serves Vast.ai and SSH targets too, but they download across the public internet and Google bills egress for that.

How authorization stays narrow: the controller asks the Colab CLI's own Python for a short-lived access token (about an hour) and keeps it in memory only. For each transfer it exchanges that token at Google's Security Token Service for a [Credential Access Boundary](https://cloud.google.com/iam/docs/downscoping-short-lived-credentials) token that can read (`roles/storage.objectViewer`) or write (`roles/storage.objectUser`) exactly one object, and sends only that narrowed token to the worker over the materializer's protected standard input. A worker can never list the bucket or touch another object. Before the first transfer the controller checks that the bucket belongs to the configured project, and the worker proves it can reach the bucket by reading an absent probe object. If the Colab CLI is not installed or signed in, queuing fails with a message to click **Login** on a Google Colab Configuration node.

## Configuration

Boolean values accept `1`, `true`, `yes`, `on`, `0`, `false`, `no`, and `off`.

### Routing And Metadata

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFY_MODAL_ROUTE_PATH` | `/modal/queue_prompt` | Queue endpoint registered by the backend. |
| `COMFY_MODAL_MARKER_PROPERTY` | `is_modal_remote` | Workflow property used to mark remote nodes. |

### Paths And Sync

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFYUI_ROOT` | auto-discovered | Preferred ComfyUI checkout root for tests and path resolution. |
| `COMFY_MODAL_COMFYUI_ROOT` | auto-discovered | Modal-Sync-specific ComfyUI checkout override, used after `COMFYUI_ROOT`. |
| `COMFY_MODAL_CUSTOM_NODES_DIR` | auto-discovered | `custom_nodes` directory to bundle and mirror. |
| `COMFY_MODAL_LOCAL_STORAGE_ROOT` | `/tmp/comfyui-modal-sync-storage` | Local mirror root for local mode, tests, and dry runs. |
| `COMFY_MODAL_REMOTE_STORAGE_ROOT` | `/storage` | Mounted storage root inside remote workers. |
| `COMFY_MODAL_CUSTOM_NODES_ARCHIVE` | `custom_nodes_bundle.zip` | Base archive name used for custom-node bundle paths. |
| `COMFY_MODAL_SYNC_CUSTOM_NODES` | `false` in local mode, `true` otherwise | Force-enable or disable custom-node bundle sync. |
| `COMFY_MODAL_R2_ENABLED` | `false` | Enable the shared R2 backing cache for Vast.ai and SSH Docker storage. |
| `COMFY_MODAL_R2_ACCOUNT_ID` | unset | Cloudflare account ID used to derive the R2 S3 endpoint. |
| `COMFY_MODAL_R2_BUCKET` | unset | Private R2 bucket containing content-addressed objects. |
| `COMFY_MODAL_R2_ACCESS_KEY_ID` | unset | Controller-only R2 API-token access key ID. |
| `COMFY_MODAL_R2_SECRET_ACCESS_KEY` | unset | Controller-only R2 API-token secret access key. |
| `COMFY_MODAL_R2_ENDPOINT_URL` | account R2 endpoint | Optional credential-free HTTPS S3 endpoint override. |
| `COMFY_MODAL_R2_KEY_PREFIX` | `comfy-modal-cache/v1/blobs/sha256` | Immutable object-key namespace shared by compatible installations. |
| `COMFY_MODAL_R2_WRITE_BACK` | `async` | Cache population mode: idle-background `async` or read-only `off`; legacy `sync` values migrate to `async`. |
| `COMFY_MODAL_R2_URL_TTL_SECONDS` | `21600` | Presigned URL lifetime, from 1 second through R2's 7-day limit. |
| `COMFY_MODAL_R2_MULTIPART_PART_MIB` | `256` | Multipart upload part size, from 5 MiB through 5 GiB. |
| `COMFY_MODAL_R2_SINGLE_UPLOAD_MAX_MIB` | `100` | Maximum file size sent with one signed PUT, capped at 5 GiB. |
| `COMFY_MODAL_CLOUDFLARE_OAUTH_CLIENT_ID` | unset | Public Cloudflare OAuth client ID used by the R2 node Login button. |
| `COMFY_MODAL_CLOUDFLARE_OAUTH_REDIRECT_URI` | loopback page origin | Exact registered OAuth callback; required for non-loopback ComfyUI URLs. |
| `COMFY_MODAL_CLOUDFLARE_OAUTH_SCOPES` | `account-settings.read workers-r2.write` | Space- or comma-separated scope IDs configured on the Cloudflare OAuth client. |

### Modal Deployment

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFY_MODAL_EXECUTION_MODE` | `remote` | Set to `local` to run rewritten components inside the local ComfyUI process (development only). Remote workers set `local` for themselves. |
| `MODAL_ENVIRONMENT` | active Modal profile or workspace default | Modal environment used for app deployment, lookup, status, and billing. |
| `COMFY_MODAL_APP_NAME` | `comfy-modal-sync-<instance_id>` | Explicit Modal app name override; otherwise derived from the persistent per-installation identity. |
| `COMFY_MODAL_INSTANCE_ID_PATH` | `<ComfyUI user directory>/.comfy-modal-sync-instance-id` | Override the persistent identity file location. |
| `COMFY_MODAL_SECRET_NAME` | `comfy` | Modal secret collection injected into every remote worker as environment variables. |
| `COMFY_MODAL_VOLUME_NAME` | `comfy-universal-storage` | Modal volume name for synced assets and bundles. |
| `COMFY_MODAL_AUTO_DEPLOY` | `true` | Deploy or replace the configured app when lookup fails or its runtime fingerprint is stale. |
| `COMFY_MODAL_ALLOW_EPHEMERAL_FALLBACK` | `false` | Allow temporary `app.run()` execution when deployed lookup fails. |
| `COMFY_MODAL_TERMINATE_CONTAINER_ON_ERROR` | `true` | Make a remote worker exit after surfacing a crash. |

### Self-Hosted SSH And Vast.ai

| Variable | Default | Purpose |
| --- | --- | --- |
| `VAST_API_KEY` | unset | Vast.ai account API key, required for Vast execution. |
| `COMFY_MODAL_VAST_IMAGE` | unset | Public worker image reference required for Vast execution. Tags are accepted for registry lookup, but every instance is launched with the resolved immutable `linux/amd64` digest. |
| `COMFY_MODAL_VAST_API_BASE_URL` | Vast.ai production API | Override for the local API simulator; non-loopback values must be HTTPS. |
| `COMFY_MODAL_VAST_SSH_IDENTITY_FILE` | SSH default identity | Absolute private-key path when the Vast account does not use the default SSH identity. |

### Google Colab CLI And SSH

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFY_MODAL_COLAB_CLI` | `colab` on `PATH`, then `~/.local/bin/colab`, then the node's private install | Absolute path of the Colab CLI executable. It is also used as the SSH `ProxyCommand`, which runs without your interactive `PATH`. |
| `COMFY_MODAL_COLAB_CLI_REQUIREMENT` | `google-colab-cli>=0.8.1` | Package requirement used when the node installs the CLI itself. |
| `COMFY_MODAL_COLAB_CLI_CONFIG` | CLI default (`~/.config/colab-cli/sessions.json`) | Alternative Colab CLI session file, passed as `--config`. |
| `COMFY_MODAL_COLAB_CLI_AUTH` | CLI default (`oauth2`) | Colab CLI authentication mode, `oauth2` or `adc`. |
| `COMFY_MODAL_COLAB_SSH_IDENTITY_FILE` | `~/.ssh/id_ed25519` or `id_ecdsa`, else a dedicated generated key | SSH key whose public half is sent to Colab and whose private half authenticates. |

New workflow SSH host settings (destinations, cost, worker limits, VRAM reserve, tags) live in **SSH Configuration** nodes. The **Settings → Remote Execution: SSH environments** panel remains the legacy installation-wide registry and preflight interface.

### Modal State Stores

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFY_MODAL_INTERRUPT_DICT_NAME` | `<app_name>-interrupts` | Shared Modal `Dict` for cancellation flags. |
| `COMFY_MODAL_NODE_CACHE_DICT_NAME` | `<app_name>-node-cache` | Shared Modal `Dict` for persisted transport-safe node outputs. |
| `COMFY_MODAL_SESSION_BRIDGE_DICT_NAME` | `<app_name>-session-bridges` | Shared Modal `Dict` for durable session bridge metadata. |
| `COMFY_MODAL_INVOCATION_DICT_NAME` | `<app_name>-invocations` | Shared Modal `Dict` for idempotent invocation lifecycle and result metadata. |
| `COMFY_MODAL_SYNC_INDEX_DICT_NAME` | `<app_name>-sync-index` | Shared Modal `Dict` for mirrored asset and bundle digests. |
| `COMFY_MODAL_SNAPSHOT_PROFILE_DICT_NAME` | `<app_name>-snapshot-profiles` | Shared Modal `Dict` for loader snapshot profile records. |
| `COMFY_MODAL_NODE_CACHE_MAX_BYTES` | `10485760` | Maximum raw output size (10 MiB) eligible for persisted node caching in the Modal Dict, well below Modal's 100 MiB per-object limit; entries expire after 7 days without reads or writes. `0` disables. |
| `COMFY_MODAL_BRIDGE_INLINE_MAX_BYTES` | `4194304` | Maximum serialized bridge value retained inline before Volume offload. |
| `COMFY_MODAL_INVOCATION_RESULT_INLINE_MAX_BYTES` | `4194304` | Maximum completed invocation result retained inline before Volume offload. |

### Runtime Sizing And Warmup

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFY_MODAL_GPU` | `RTX-PRO-6000` | Fallback Modal GPU for workflows or API clients without `workflow.extra.comfy_modal.gpu`; the context-menu selection is authoritative for normal UI runs. |
| `COMFY_MODAL_ENABLE_MEMORY_SNAPSHOT` | `true` | Enable Modal CPU memory snapshots. |
| `COMFY_MODAL_ENABLE_GPU_MEMORY_SNAPSHOT` | `true` | Enable Modal GPU memory snapshots for profiled loader states. |
| `COMFY_MODAL_SCALEDOWN_WINDOW` | `600` | Seconds to keep idle Modal containers warm when the workflow's Modal Configuration does not set cooldowns. |
| `COMFY_MODAL_LOCAL_GAP_KEEPALIVE_SECONDS` | `900` | Maximum time to retain a matching worker slot across a remote → local → remote workflow gap; `0` disables pulses. |
| `COMFY_MODAL_LOCAL_GAP_KEEPALIVE_INTERVAL_SECONDS` | `15` | Seconds between worker-retention pulses during a local gap. |
| `COMFY_MODAL_MIN_CONTAINERS` | `0` | Minimum warm containers. |
| `COMFY_MODAL_MAX_CONTAINERS` | unset | Optional installation-wide upper bound on simultaneously scaled Modal containers. Unlike a workflow's `instance_count`, it is deployed with each app, so changing it redeploys them. |
| `COMFY_MODAL_BUFFER_CONTAINERS` | unset | Optional spare warm containers above current load. |
| `COMFY_MODAL_MAX_INFLIGHT_CALLS` | `4` | Maximum local remote calls dispatched at once; mapped fan-out is clamped to this budget. |
| `COMFY_MODAL_EXECUTION_TIMEOUT_SECONDS` | `3600` | Maximum runtime for one remote workflow call. |
| `COMFY_MODAL_STARTUP_TIMEOUT_SECONDS` | `900` | Maximum container startup and snapshot-restore time. |
| `COMFY_MODAL_LLM_MAX_RESIDENT_MODELS` | `2` | Maximum LLM profiles retained per warm GPU worker before LRU eviction. |
| `COMFY_MODAL_LLM_RESERVE_FREE_GB` | `24.0` | Default minimum free VRAM retained for ComfyUI-managed image and video models; the node can override per request. |
| `COMFY_MODAL_LLM_VLLM_EXECUTION_MODE` | `auto` | `auto` uses eager for a container's first workflow and promotes to throughput on its second; `eager` and `throughput` pin one mode. |
| `COMFY_MODAL_LLM_MEMORY_RECOVERY_TIMEOUT_SECONDS` | `15.0` | Maximum post-eviction wait for CUDA free memory before retiring the worker and retrying once on a fresh worker. |
| `COMFY_MODAL_LLM_MIN_FREE_DISK_GB` | `8.0` | Free storage that must remain after staging the model bytes not already present in a resumable snapshot. |
| `COMFY_MODAL_LLM_STAGE_LEASE_TIMEOUT_SECONDS` | `7200` | Maximum wait for a foreign or legacy snapshot lease; dead local process owners are reclaimed immediately and live leases heartbeat. |
| `COMFY_MODAL_LLM_STAGE_LEASE_HEARTBEAT_STALE_SECONDS` | `300` | Age after which a structured lease with a missing heartbeat is reclaimable, including after its former worker container disappears. Must exceed two heartbeat intervals. |
| `COMFY_MODAL_LLM_STAGE_NO_PROGRESS_TIMEOUT_SECONDS` | `600` | Maximum silence between model-staging events before the controller terminates the transport and requests provider-side cancellation. |
| `COMFY_MODAL_STREAM_EVENT_QUEUE_MAXSIZE` | `256` | Maximum buffered remote progress/result envelopes; stale progress is coalesced when full. |
| `COMFY_MODAL_ENABLE_PROACTIVE_WARMUP` | `true` | Start background warmup from runtime parallelism signals and planner lookahead. |
| `COMFY_MODAL_ENABLE_LOADER_PREWARM` | `true` | During warmup, execute synthetic loader prompts for root literal model-loader nodes. |
| `COMFY_MODAL_LOADER_PREWARM_WORKERS` | `2` | Maximum independent loader plans executed concurrently in one worker during prewarm. |

### Cancellation And Logs

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFY_MODAL_REMOTE_CANCEL_GRACE_SECONDS` | `2.0` | How long the local proxy waits after propagating cancellation before releasing the local prompt. |
| `COMFY_MODAL_REMOTE_CANCEL_RESTART_SECONDS` | `1.0` | How long a remote worker waits after observing cancellation before exiting if execution is still stuck. |
| `COMFY_MODAL_STREAM_REMOTE_CONTAINER_LOGS` | `false` | Mirror live Modal container logs, including each container's startup and snapshot line, into local ComfyUI stderr during streamed executions. |
| `COMFY_MODAL_CUDNN_AUTOTUNE` | `true` | Let cuDNN time its exact convolution algorithms once per input shape and keep the fastest, which mainly speeds up VAE decoding on remote workers. Images are unchanged. Lossy ComfyUI `--fast` options (SageAttention, fp8 matmul, fp16 accumulation) are never enabled. Changing it redeploys the Modal app. |

## Troubleshooting

- **Git-based custom-node requirements or gVisor kernel-marker errors during image builds**: update this extension and restart ComfyUI. Worker images include Git and upgrade to the pinned pip before installing custom-node requirements. The next remote run rebuilds an outdated deployment when auto-deploy is enabled.

- **App not found or deleted**: leave `COMFY_MODAL_AUTO_DEPLOY=true` so the next lookup deploys the app again.
- **Changed the workflow GPU**: just queue the next remote run — Modal-Sync looks up or builds the GPU-specific app without touching the previous one.
- **Remote mode still uses local mirror storage**: check that `COMFY_MODAL_EXECUTION_MODE` is not set to `local` in the environment that launches ComfyUI, then restart with the Modal SDK available so sync and invocation resolve the same mode.
- **Missing custom node class on the remote worker**: ensure custom-node sync is enabled, check the worker logs for import failures, and confirm the package's Python dependencies are listed in its `requirements.txt`.
- **`UNETLoader` reports `Could not detect model type` for a synced Flux-style model**: Modal-Sync aliases saved RMSNorm `.weight` keys to ComfyUI's `.scale` form before remote model detection, but the model still has to be supported by the ComfyUI checkout packaged into the worker.
- **Boundary validation fails on `MODEL`, `CLIP`, `VAE`, `CONDITIONING`, or similar**: include the upstream producer in the remote region, or use `Enable on Upstream Nodes`.
- **`Dependency cycle detected` after rewrite**: inspect local `comfy.log` for the proxy-graph diagnostics and cycle path.
- **Cancellation finishes locally while the back-end is still busy**: the local prompt is released after the grace window; remote cleanup or worker retirement may still be completing.
- **A Vast worker disappears during execution**: current worker images compare Linux cgroup memory counters around every relayed invocation and return a structured postmortem with the RAM limit, OOM-kill delta, and bounded tail of `/storage/logs/vast-worker.log`. An evidenced host-RAM OOM is terminal and is not retried on the same undersized instance; a process loss without an OOM delta is retried once after a worker restart. Rebuild the Vast worker image if an older lease reports that no structured postmortem was available.
- **A run finishes almost instantly with no new images**: ComfyUI reused cached outputs because every input, including seeds, matched an earlier run. Seeds set to `randomize` change only after a prompt is queued, so a freshly loaded workflow repeats its saved seeds once.
- **Cold starts are slow**: check the `Modal container startup` lines (see [Cold Starts And Snapshots](#cold-starts-and-snapshots)). `kind=boot` is expected on the first run after a deploy and the first time a pool lands on a new cloud provider. A container that is slow to appear at all is usually waiting for Modal GPU capacity.
- **Remote container logs are missing from the local log**: start ComfyUI with `COMFY_MODAL_STREAM_REMOTE_CONTAINER_LOGS=true`, or fetch them with `<comfyui-venv>/bin/python -m modal container logs <container-id> --since 1h` while the container is still listed by `modal container list`.
- **Remote behavior does not reflect a local code update**: redeploy the configured Modal app, or rebuild the SSH/Vast worker image, so remote workers use the current code.

## Development

Manage the project with `uv`:

```bash
uv sync --group test
uv run pytest
```

The test group installs real PyAV and the same ComfyUI support-library pins as workers. Unit tests import the cloud entrypoint without constructing Modal resources, even when the remote extra is installed; live provider tests require explicit opt-in.

Tests look for ComfyUI in `COMFYUI_ROOT` first, then `COMFY_MODAL_COMFYUI_ROOT`, then an installed parent checkout, then `~/git/ComfyUI`. To run against a temporary checkout:

```bash
git clone --depth 1 --branch v0.46.0 https://github.com/comfyanonymous/ComfyUI.git /tmp/comfyui-modal-test/ComfyUI
UV_PROJECT_ENVIRONMENT=/tmp/comfyui-modal-test-env uv sync --group test
COMFYUI_ROOT=/tmp/comfyui-modal-test/ComfyUI \
  /tmp/comfyui-modal-test-env/bin/python -m pytest
```

For full local development including the remote and Apple-local extras, use `uv sync --extra remote --extra local-apple --group test`.

### Continuous Integration

The **Tests** workflow (`.github/workflows/tests.yml`) runs the full suite on every pull request to `main`, on every push to `main`, and on demand. It runs on Ubuntu with Python 3.14, CPU-only PyTorch, the `remote` extra, and a ComfyUI checkout pinned by `COMFYUI_VERSION` (currently `v0.46.0`). Its **Test suite** job is a required status check on `main`, so a pull request cannot merge until the suite passes. To test against a newer ComfyUI release, change `COMFYUI_VERSION` in the workflow and let the pull request's run validate it.

On a machine with neither CUDA nor Apple MPS, the test harness puts ComfyUI in `--cpu` mode before `comfy.model_management` chooses a device. To rehearse the CI configuration on a Mac, run `COMFY_MODAL_TEST_FORCE_CPU=1 COMFYUI_ROOT=<checkout> uv run pytest`.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) maps each subsystem to the module that owns it. [docs/LEARNINGS.md](docs/LEARNINGS.md) records design decisions and lessons learned from live runs.

### Differential workflow tests

The default test run compares outputs from the plain ComfyUI scheduler and the
rewritten prompt across representative local and remote placements. The harness
uses deterministic CPU fixtures, the real prompt rewriter and cloud executor,
and an in-memory transport with durable state that survives simulated worker
recycling. It needs a ComfyUI v0.46.0 checkout and does not contact Modal.

Use `-m exhaustive` to run just the larger placement matrix. It covers all
assignments on graphs up to eight nodes and uses seeded pairwise sampling on
larger graphs. Set `COMFY_MODAL_TEST_EXHAUSTIVE=1` to include it in the full suite.

```bash
COMFYUI_ROOT=/path/to/comfyui-v0.46.0 COMFY_MODAL_TEST_FORCE_CPU=1 uv run pytest -m exhaustive
```

### Vast.ai API Simulator

Vast development and CI need no live credentials or billable instances. Start the stateful local simulator:

```bash
uv run python scripts/run_vast_api_simulator.py --port 8099 --api-key vast-test-key
```

It implements the account check, offer search, offer-rental races, instance lifecycle, and destruction paths used by the extension, with default offers covering 24 GB, 48 GB, and 80 GB GPU tiers. Point the production client at it for offline work:

```bash
export VAST_API_KEY=vast-test-key
export COMFY_MODAL_VAST_API_BASE_URL=http://127.0.0.1:8099
```

The production client accepts plaintext HTTP only for loopback addresses; live credentials are sent only to HTTPS endpoints.

### Live Canaries And Benchmarks

Live canaries are opt-in because they authenticate against real providers, start real GPU capacity, and may incur charges. All ordinary tests remain local-only.

The Modal canaries validate the deployed runtime fingerprint, binary tensor transport with durable duplicate replay, two-call remote concurrency, and cancellation propagation:

```bash
COMFY_MODAL_RUN_LIVE_CANARIES=1 \
COMFY_MODAL_EXECUTION_MODE=remote \
uv run --extra remote pytest -q tests/test_live_modal_canary.py
```

The Vast canary rents bounded capacity, verifies the real worker, and destroys it by default (set `COMFY_MODAL_VAST_KEEP_CANARY=1` to deliberately retain the lease, with a one-hour idle retention):

```bash
COMFY_MODAL_RUN_LIVE_VAST=1 uv run pytest -q tests/test_live_vast_canary.py
```

[`scripts/benchmark_modal_llm.py`](scripts/benchmark_modal_llm.py) is a billable standalone harness for measuring cold-start and resident-engine LLM performance on a dedicated Modal app; see its `--help` for options.

### Registry Metadata

The repository is structured as a ComfyUI Registry node pack with metadata in [`pyproject.toml`](pyproject.toml) and a publish workflow in [`.github/workflows/publish_action.yml`](.github/workflows/publish_action.yml). The registry pack name is `modal-sync`, the display name is `Modal Sync`, and the current publisher id is `ttulttul`.

[`modal_test_workflow.json`](modal_test_workflow.json) is a checked-in smoke artifact from a successful remote run, not a pristine authoring workflow. For a workflow to start from, use [`examples/Mapped Variations Progressive Preview.json`](examples/Mapped%20Variations%20Progressive%20Preview.json).

## Current Limitations

- Remote execution is component-based: a local gap in the middle of a remote chain still requires transport-safe values at each boundary.
- Non-JSON, non-bytes, non-tensor payloads are not supported across the local/remote boundary.
- The Vast.ai back-end currently supports public worker images only; private-registry credentials are deliberately not stored in workflows.
- Google Colab runtimes are installed from scratch the first time they are used, so the first prompt on a new runtime waits for dependency installation and a full model sync; Colab disks are not persistent between runtimes, so an R2 backing cache helps most here. TPU runtimes are not supported, and the Colab compute-unit rates used for planning are estimates.
- Workflow files captured after a remote run may include internal proxy nodes such as `ModalUniversalExecutor`; they are useful as regression fixtures but are not clean source workflows.
