"""SD/SDXL UNet block streaming: ``offload="stream"`` shuttles the UNet's
down/mid/up blocks per-forward so SDXL fits a 4 GB card (the ComfyUI --lowvram
analog). Mirrors test_flux_offload.py for the conv backbone."""
import contextlib

import pytest
import torch

from diffucore import runtime
from diffucore.models.unet import UNetConfig, UNetModel
from diffucore.runtime import stream_blocks

_UNET_BLOCK_ATTRS = ("input_blocks", "middle_block", "output_blocks")


def _tiny_unet():
    cfg = UNetConfig(
        in_channels=4, model_channels=32, out_channels=4, num_res_blocks=1,
        attention_resolutions=(1,), channel_mult=(1, 2), num_heads=2,
        context_dim=64, transformer_depth=1,
    )
    torch.manual_seed(0)
    return UNetModel(cfg).eval(), cfg


def _inputs(cfg, device="cpu"):
    g = torch.Generator().manual_seed(1)
    return dict(
        x=torch.randn(1, cfg.in_channels, 16, 16, generator=g).to(device),
        timesteps=torch.tensor([0.5], device=device),
        context=torch.randn(1, 4, cfg.context_dim, generator=g).to(device),
    )


def _streamed_count(model):
    # one streamed unit per block in each list; middle_block (an nn.Sequential)
    # streams at sub-layer granularity, so its len() is its sub-module count.
    return sum(len(getattr(model, a)) for a in _UNET_BLOCK_ATTRS)


def test_stream_blocks_unet_transparent_and_streams_all():
    model, cfg = _tiny_unet()
    x = _inputs(cfg)
    with torch.no_grad():
        ref = model(**x)

    n = stream_blocks(model, _UNET_BLOCK_ATTRS, torch.device("cpu"), torch.device("cpu"))
    assert n == _streamed_count(model)

    with torch.no_grad():
        out = model(**x)
    assert torch.allclose(ref, out, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stream_blocks_unet_matches_resident_on_cuda():
    dev = torch.device("cuda")
    model, cfg = _tiny_unet()
    x = _inputs(cfg, device="cuda")
    with torch.no_grad():
        ref = model.to(dev)(**x)

    model = model.cpu()
    stream_blocks(model, _UNET_BLOCK_ATTRS, dev, torch.device("cpu"))
    # small modules resident on GPU, blocks parked on CPU
    assert next(model.time_embed.parameters()).device.type == "cuda"
    assert next(model.out.parameters()).device.type == "cuda"
    assert next(model.input_blocks[0].parameters()).device.type == "cpu"

    with torch.no_grad():
        out = model(**x)
    assert out.device.type == "cuda"
    assert torch.allclose(ref, out, atol=1e-4)
    # each block returns to CPU after its forward (resident VRAM stays bounded)
    assert next(model.output_blocks[-1].parameters()).device.type == "cpu"
    assert next(model.middle_block[0].parameters()).device.type == "cpu"


class _FakeStream:
    """A stream whose GPU runs nothing until an event on it is synchronized, so
    the CPU is as far ahead as it can get."""

    def __init__(self):
        self.queued = 0   # work enqueued so far
        self.done = 0     # work the GPU has finished

    def wait_event(self, event):
        pass


class _FakeEvent:
    def record(self, stream):
        self.stream, self.at = stream, stream.queued

    def synchronize(self):
        self.stream.done = max(self.stream.done, self.at)


def test_prefetch_waits_for_dropped_groups_before_upload(monkeypatch):
    """The side-stream streamer on CPU with fake streams. A dropped copy stays
    allocated until the compute stream has run its last use, so every upload
    must find at most one other group resident or still in use."""
    compute = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    dropped = set()   # compute-stream position of each dropped group's last use
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: dropped.add(stream.queued))

    cpu = torch.device("cpu")
    streamer = runtime._GroupStreamer([[torch.nn.Linear(4, 4)] for _ in range(5)], cpu, cpu, pin=False)
    on_device = []
    upload = runtime._upload

    def counting_upload(master, device, dtype, non_blocking=False):
        in_use = sum(at > compute.done for at in dropped)
        on_device.append(sum(streamer.resident) + in_use)
        return upload(master, device, dtype, non_blocking)

    monkeypatch.setattr(runtime, "_upload", counting_upload)
    for _ in range(2):                    # two forwards: the second starts with groups dropped
        for gi in range(streamer.n):
            streamer.pre(gi)
            compute.queued += 1           # the group's forward
            streamer.post(gi)
    assert on_device and max(on_device) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stream_blocks_prefetch_bounds_memory_when_gpu_lags_on_cuda():
    """With the GPU far behind the CPU (each block sleeps on the compute stream),
    prefetch still reserves about two groups' weights, not one per block."""

    class _SlowBlock(torch.nn.Linear):
        def forward(self, x):
            torch.cuda._sleep(20_000_000)
            return super().forward(x)

    class _Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(_SlowBlock(4096, 4096) for _ in range(8))

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    dev = torch.device("cuda")
    model = _Stack().eval()
    stream_blocks(model, ("blocks",), dev, torch.device("cpu"), prefetch=True)
    x = torch.randn(1, 4096, device=dev)
    group_bytes = sum(t.nbytes for t in model.blocks[0].parameters())
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(x)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_reserved() - base <= 3 * group_bytes
