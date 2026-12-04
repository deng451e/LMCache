# Plan: GDS overlap on the DMAContext interface

Status: **draft plan for review, no code yet.** Not meant to merge as is.

The optimization is Dongjoo's (`DongDongJu`), designed and measured in
[LMCache/LMCache#5701](https://github.com/LMCache/LMCache/pull/5701). This
plan rebuilds it on the `DMAContext` interface that #7076 put on `dev`
(see [multi_l1_transfer.md](multi_l1_transfer.md)).

## What #5701 does

Up to four aligned cuFile transfers overlap within one GPU cache context.

- Each chunk of an eligible run gets a staging slot; each slot has its own
  stream.
- A slot stream first waits on an event recorded on the cache context's
  stream (block ids, earlier gathers).
- Retrieve: cuFile read on the slot stream, host synchronize and byte-count
  check, scatter kernel on the slot stream, synchronize, slot free.
- Store: gather kernel on the slot stream, cuFile write, synchronize and
  check.
- FIFO over slots. The handler thread blocks in the synchronize, so on return
  everything has finished.
- Aligned I/O: slot streams are registered with the cuFile aligned flag;
  every object group region starts on a 64 KiB address; the physical length
  is the logical length rounded up to 4 KiB, tail zeroed on write;
  registration regions are at most 16 MiB and cut at slot boundaries.
- One group at a time per slab, so two cache contexts on one slab take turns.
  Lifting that was the planned part 2/2.
- A run that is not eligible (packed allocation, mixed owners, ineligible
  objects, missing host block ids, aliased restore destinations, partial
  tails) takes the ordered path.

Its measurements (Qwen3.8-27B, one NVMe drive, XFS, cuFile 1.16.1): disk-hit
time to first token about 2.2 to 3.6 s on the ordered path, about 0.52 to
0.60 s with four aligned slots. These are #5701's numbers, not rerun here.

## Mapping onto the current interface

| #5701 piece | On the current interface |
|---|---|
| `NvmeDmaEngine.stage_overlapped` (eligibility, slot FIFO, drain) | `NvmeDmaContext.maybe_execute_bulky_transfer`; returns False before submitting anything when a run is not eligible |
| `launch_kernels` and `scatter_is_order_free` callbacks from `staged.py` | Not needed. The context calls `run_staged_loop` with batch size 1 and its own `run_step`, handing each step a one-slot view of its staging. The alias check uses `BulkyTransfer.block_ids_host` |
| `OverlappedStager`, `get_engine`, the `staged.py` and `dispatch.py` edits | Dropped; shared transfer code is unchanged |
| `SlotStreamContext` and its CUDA implementation | Dropped. The context creates its slot streams with `create_dma_stream()` in `__init__`, records the inputs-ready event on the cache context's stream, drains them in `close` |
| 64 KiB layout in `_TempGPUBuffer` (`staging_alignment`, `aligned_object_sizes`, `narrow`) | `allocate_dma_staging(slots, 64 KiB)` returning a `SlotStaging`, held by the NVMe context |
| `SlottedBufferRegistration`, alignment passed through `create_cache_context` | Dropped. The context registers its own buffer and streams with the GDS module and deregisters in `close` |
| `gds_context.py`: per-region I/O plans, aligned stream registration, `synchronize_and_check`, `io_concurrency`, `io_scope`, teardown fixes | Stays in `gds_context.py`, plus one query for whether a slab is live |
| `io_concurrency` config and CLI flag, cuFile aligned-stream flag | Kept |

The NVMe context allocates nothing when no GDS slab is live in the process.

## SlotStaging changes

1. Every object group region starts on a multiple of `alignment` and is
   padded to one. With the default alignment of 1 nothing changes.
2. The first byte and the end of the allocation are aligned in real memory
   (over-allocate, then slice). #7148 has this exact change already.
3. A read-only `object_group_sizes`: the logical bytes of each object group.

Effect on the NIC context of #7148: none for a model with one object group.
With several object groups each later group moves up by less than one
alignment unit; its slot stride, slot view and whole-buffer registration
still hold. Both branches edit the same lines of `dma_resources.py`.

## The cache context's own staging buffer

Recommended: the NVMe context owns all of its staging. It sets its staging to
its own slots, so the ordered path and the unfull chunk use them too, and the
`GDSBufferRegistration` passed in `_create_cache_context` and qstore is
removed.

- Without a GDS L1: that registration is a no-op today and the new context
  allocates nothing. No cost.
- With a GDS L1: one extra buffer of `max_batch_size` (4) chunks per cache
  context, plus under 64 KiB of padding per object group per slot. For
  #5701's benchmark objects (about 64 MB each) roughly 0.26 GB per GPU.

Alternative: keep the ordered fallback on the cache context's registered
buffer and allocate only `io_concurrency` slots. Less memory, but two
registrations and the engine-specific plumbing stays in the cache context.

## Failure handling

#5701 left this open: a short I/O after a successful drain and a failed
stream synchronization both surfaced as `RuntimeError`, and with completion
unconfirmed the release callback on the cache context's stream could run
while slot DMA was pending.

- Short I/O after a confirmed drain raises a distinct error. The DMA has
  finished, so the slot is reusable.
- Unconfirmed drain (the synchronize itself failed): before leaving the
  transfer on any path, the context records an event on every slot stream
  with submitted work and makes the cache context's stream wait on them. The
  handler queues the read-lock release, the write commit or abort, and the
  engine's event on that stream, so they run after the slot DMA. This is a
  stream event, not a word a host thread writes.
- An unconfirmed slot's submissions stay alive behind that event; its next
  use is ordered behind the pending DMA on its own stream.
- Residual gap: if the event cannot be queued (CUDA context dead), the
  context marks itself failed, declines later runs, and keeps its buffer
  registered and allocated at close. The handler would still try to release
  locks; preventing that needs a handler change that is not planned here.

Open PRs #6923 and #7138 add byte-count checks to the ordered path
(issue #6889) and overlap with this.

## Proposed split

| PR | Content | Rough size (src / test) | Tests |
|---|---|---|---|
| A | `SlotStaging` changes | 50 / 70 | CPU |
| B | NVMe context owns registered aligned slots, ordered path unchanged; remove the handler and qstore registration | 250 / 250 | CPU with a fake backend; guarded real cuFile roundtrip |
| C | Aligned slot streams in `gds_context.py`, backend flag, `io_concurrency` config, distinct errors | 250 / 250 | CPU with fakes; guarded real cuFile |
| D | The overlap in `NvmeDmaContext`, design doc update | 250 / 350 | CPU with fakes for FIFO, each decline case, short I/O, the failure fence; real cuFile for byte-exact roundtrip and serving numbers |
| E (optional) | Remove `BufferRegistration` plumbing from `create_cache_context` and the cuda, gcu and musa contexts | small | CPU |

Real cuFile needs a machine with nvidia-fs or a P2PDMA-capable kernel and a
local NVMe drive. The shared servers used so far have neither.

To verify on a GPU before PR D: `create_dma_stream` on CUDA returns a
`torch.cuda.Stream`, which may come from a per-device pool and alias another
stream. #5701 used privately owned streams. If confirmed, the CUDA override
needs a small fix.

## Open questions

1. Whether to contact DongDongJu before a PR appears; why #5701 was closed is
   not stated in its thread.
2. PR A before or after #7148.
3. Staging ownership: the extra four-chunk buffer, or the lower-memory
   alternative.
4. Whether the ordered path's byte checks are left to #6923 and #7138.
5. Which machine runs the real cuFile tests.
6. Whether PR E is wanted.
