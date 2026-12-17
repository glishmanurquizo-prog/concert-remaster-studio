"""Verification suite for Milestone 2.6:
- CausalMemoryCacheAdapter (INIT/ACTIVE static graphs + 2x2 per-tile isolation)
- ADR-10 Phase B: StatefulTrtVaeDecoder (TensorRT 10.15.1.29 STRONGLY_TYPED Decoder Only)
- Practical-RIFE v4.25 real IFNet PyTorch/TRT executor + v4.26 heavy hard ban
- ADR-10 Phase C: Nebius AI Cloud (Spot cap <= $1.35/h, SIGTERM -> R2, strict DELETE)
- DPAPI Vault (Nebius + R2) & /api/batches/estimate multi-cloud arbitrage comparison
"""

from __future__ import annotations

import ast
import json
import signal
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.main import create_app
from apps.api.services.modal_orchestrator import resolve_decoder_backend_telemetry
from core.color_and_vfi.vfi_rife import (
    IFNetV425,
    PracticalRifeV425Engine,
    validate_rife_version_policy,
)
from core.vsr_cloud.kill_switch import redact_secrets, universal_kill_switch
from core.vsr_cloud.modal_app import (
    RIFE_V425_DEFAULT_MODEL,
    load_versions_lock,
    stage0_sync_weights,
)
from core.vsr_cloud.providers.nebius_backend import (
    NEBIUS_GPU_PRESET,
    NEBIUS_OS_IMAGE,
    NEBIUS_SPOT_MAX_CAP_USD_H,
    NebiusBackend,
    NebiusInstanceSpec,
    SpotPricingPolicy,
)
from core.vsr_cloud.providers.r2_store import (
    InMemoryR2S3Client,
    R2Config,
    R2Store,
)
from core.vsr_cloud.trt_vae_decoder import (
    DEFAULT_TRT_BUILD_TIMEOUT_S,
    DEFAULT_TRT_DECODE_TEMPORAL_SLICE,
    MAX_TRT_WORKSPACE_BYTES,
    MIN_TRT_PSNR_DB,
    PINNED_TENSORRT_SPEC,
    PINNED_TENSORRT_VERSION,
    REQUIRED_ONNX_DYNAMO,
    REQUIRED_ONNX_OPSET,
    StatefulTrtVaeDecoder,
    compute_psnr_db,
    validate_onnx_export_policy,
    validate_tensorrt_version_policy,
    validate_trt_precision_policy,
)
from core.vsr_cloud.vae_accelerator import (
    CausalMemoryCacheAdapter,
    VaeSiliconAccelerator,
    make_comfy_causal_slice,
)

# ---------------------------------------------------------------------------
# Helpers & Test Doubles
# ---------------------------------------------------------------------------


class _FakeGraph:
    def __init__(self, body: Callable[[], None]) -> None:
        self._body = body
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        self._body()


class _FakeGraphBackend:
    def __init__(self) -> None:
        self.captured_count = 0

    def is_available(self, _device: torch.device) -> bool:
        return True

    def capture(self, fn: Callable[[], None], _device: torch.device) -> _FakeGraph:
        self.captured_count += 1
        return _FakeGraph(fn)


class InflatedCausalConv3d(nn.Module):
    """Deterministic causal temporal layer mimicking ComfyUI ``InflatedCausalConv3d``."""

    def __init__(self, weight_cur: float = 0.75, weight_prev: float = 0.25) -> None:
        super().__init__()
        self.weight_cur = float(weight_cur)
        self.weight_prev = float(weight_prev)
        self.causal_cache: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tail = self.causal_cache if self.causal_cache is not None else x[:, :, :1]
        shifted = torch.cat((tail, x[:, :, :-1]), dim=2)
        out = (self.weight_cur * x.float() + self.weight_prev * shifted.float()).to(dtype=x.dtype)
        self.causal_cache = x[:, :, -1:].detach().clone()
        return out


class _TinyCausalDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = InflatedCausalConv3d(0.75, 0.25)
        self.norm_out = nn.GroupNorm(1, 3)
        self.conv_out = InflatedCausalConv3d(0.80, 0.20)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        return self.conv_out(h)


class _FakeTrtLayer:
    def __init__(self, name: str, layer_type: str = "CONVOLUTION") -> None:
        self.name = name
        self.type = layer_type
        self.precision: Any = "HALF" if name.endswith("conv1") else "TRT_FLOAT32"
        self.num_outputs = 1
        self.output_types: dict[int, Any] = {}

    def get_input(self, idx: int) -> Any:
        return types.SimpleNamespace(dtype=self.precision)

    def get_output(self, idx: int) -> Any:
        return self.get_input(idx)


class _FakeTrtNetwork:
    def __init__(self, flags: int, layers: list[_FakeTrtLayer]) -> None:
        self.flags = flags
        self.layers = layers

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def get_layer(self, i: int) -> _FakeTrtLayer:
        return self.layers[i]


def _make_fake_trt_module(version: str = PINNED_TENSORRT_VERSION) -> tuple[Any, dict[str, Any]]:
    recorded: dict[str, Any] = {
        "flags": [],
        "layers": [],
        "built_plans": 0,
    }

    class _DataType:
        FLOAT = "TRT_FLOAT32"
        HALF = "TRT_FLOAT16"

    class _Flag:
        STRONGLY_TYPED = 2
        EXPLICIT_BATCH = 0

    class _Logger:
        WARNING = 1

        def __init__(self, _lvl: int) -> None:
            pass

    class _OnnxParser:
        def __init__(self, _network: Any, _logger: Any) -> None:
            self.num_errors = 0

        def parse(self, _data: bytes) -> bool:
            return True

    class _Builder:
        def __init__(self, _logger: Any) -> None:
            pass

        def create_network(self, flags: int) -> _FakeTrtNetwork:
            recorded["flags"].append(flags)
            layers = [
                _FakeTrtLayer("decoder.up.0.conv1", "CONVOLUTION"),
                _FakeTrtLayer("decoder.up.0.gn1", "NORMALIZATION"),
                _FakeTrtLayer("decoder.norm_out", "NORMALIZATION"),
                _FakeTrtLayer("decoder.conv_out", "CONVOLUTION"),
            ]
            recorded["layers"].append(layers)
            return _FakeTrtNetwork(flags, layers)

        def create_builder_config(self) -> dict[str, Any]:
            return {}

        def build_serialized_network(self, _net: Any, _cfg: Any) -> bytes:
            recorded["built_plans"] += 1
            return b"FAKE_TRT_10_15_1_29_PLAN_BYTES"

    mod = types.SimpleNamespace(
        __version__=version,
        DataType=_DataType,
        NetworkDefinitionCreationFlag=_Flag,
        Logger=_Logger,
        OnnxParser=_OnnxParser,
        Builder=_Builder,
    )
    return mod, recorded


# ---------------------------------------------------------------------------
# 1. TensorRT 10.15.1.29 Pin, ONNX opset=17/dynamo=False, STRONGLY_TYPED FP32, PSNR >= 58 dB
# ---------------------------------------------------------------------------


def test_tensorrt_version_pin_onnx_policy_strongly_typed_fp32_psnr_and_fallback(
    tmp_path: Path,
) -> None:
    """Verify exact TRT 10.15.1.29 pin, opset=17 dynamo=False, STRONGLY_TYPED FP32 GN/conv_out, PSNR>=58dB, fallback."""
    # 1. versions.lock.json pins exact tensorrt-cu13==10.15.1.29
    lock = load_versions_lock()
    assert lock.runtime.tensorrt_spec == PINNED_TENSORRT_SPEC
    assert validate_tensorrt_version_policy(lock.runtime.tensorrt_spec) == PINNED_TENSORRT_VERSION

    # Hard bans: 10.16.1.11 (TensorRT#4906) and TensorRT-RTX 1.5/1.6/1.7
    with pytest.raises(ValueError, match="TensorRT#4906"):
        validate_tensorrt_version_policy("tensorrt-cu13==10.16.1.11")
    with pytest.raises(ValueError, match="TensorRT-RTX"):
        validate_tensorrt_version_policy("tensorrt-rtx==1.5.0")
    with pytest.raises(ValueError, match="TensorRT-RTX"):
        validate_tensorrt_version_policy("TensorRT-RTX 1.6")
    with pytest.raises(ValueError, match="no autorizada"):
        validate_tensorrt_version_policy("10.14.0.1")

    # ONNX policy: dynamo=False and opset=17 strictly (reject opset=20 and dynamo=True)
    validate_onnx_export_policy(dynamo=REQUIRED_ONNX_DYNAMO, opset_version=REQUIRED_ONNX_OPSET)
    with pytest.raises(ValueError, match="opset=20"):
        validate_onnx_export_policy(dynamo=False, opset_version=20)
    with pytest.raises(ValueError, match="dynamo=False"):
        validate_onnx_export_policy(dynamo=True, opset_version=17)

    # Precision policy: ban FP8/INT8 ConvRot & non-STRONGLY_TYPED
    with pytest.raises(ValueError, match="FP8/INT8"):
        validate_trt_precision_policy(strongly_typed=True, allow_fp8_conv=True)
    with pytest.raises(ValueError, match="STRONGLY_TYPED"):
        validate_trt_precision_policy(strongly_typed=False)

    # 2. Full build & PSNR >= 58 dB atomic promotion with fake TRT 10.15.1.29
    fake_trt, trt_rec = _make_fake_trt_module(PINNED_TENSORRT_VERSION)
    onnx_calls: list[dict[str, Any]] = []

    def _fake_onnx_export(
        _model: nn.Module,
        _args: tuple[Any, ...],
        out_path: str,
        **kwargs: Any,
    ) -> None:
        onnx_calls.append(dict(kwargs))
        Path(out_path).write_bytes(b"ONNX_V17_STATEFUL_DECODER")

    def _causal_decoder_slice(
        x_lat: torch.Tensor,
        cache_in: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        prev = cache_in[0] if cache_in else x_lat[:, :, :1]
        out = (0.8 * x_lat.float() + 0.2 * prev.mean(dim=2, keepdim=True).float()).to(dtype=x_lat.dtype)
        return out, [x_lat[:, :, -1:].clone()]

    def _good_runner_factory(
        _plan_bytes: bytes,
        _in_names: Sequence[str],
        _out_names: Sequence[str],
    ) -> Any:
        class _Runner:
            def execute(
                self, lat: torch.Tensor, cache: list[torch.Tensor]
            ) -> tuple[torch.Tensor, list[torch.Tensor]]:
                out, nxt = _causal_decoder_slice(lat, cache)
                # Tiny FP16-level perturbation (~70+ dB PSNR >> 58 dB)
                return out + 1e-4, nxt

        return _Runner()

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    dec = StatefulTrtVaeDecoder(
        backend="tensorrt_fp16",
        work_mount=work_dir,
        gpu_sku="RTX-PRO-6000_sm120",
        trt_module=fake_trt,
        onnx_export_fn=_fake_onnx_export,
        runner_factory=_good_runner_factory,
    )

    # Encoder is strictly prohibited in TRT Phase B
    sample_lat = torch.rand((1, 3, 8, 8, 8), dtype=torch.float16)
    with pytest.raises(ValueError, match="SOLO"):
        dec.export_decoder_onnx(
            _causal_decoder_slice,
            stage="INIT",
            tile_hw=(640, 960),
            sample_latent=sample_lat,
            phase="encode",
        )

    # Run 16 latents -> 1 INIT (8) + 1 ACTIVE (8)
    tile_latents = torch.rand((1, 3, 16, 8, 8), dtype=torch.float16)
    out_trt = dec.decode_tile_slices(
        tile_latents, _causal_decoder_slice, tile_hw=(640, 960), slice_latents=8
    )
    assert out_trt.shape == tile_latents.shape
    assert out_trt.dtype == torch.float16
    assert dec.effective_backend == "tensorrt_fp16"

    # Verify ONNX export used dynamo=False, opset=17, and explicit causal cache I/O
    assert len(onnx_calls) == 2
    assert all(c["dynamo"] is False and c["opset_version"] == 17 for c in onnx_calls)
    assert onnx_calls[0]["input_names"] == ["latent_slice"]
    assert onnx_calls[0]["output_names"] == ["decoded_rgb", "cache_out_0"]
    assert onnx_calls[1]["input_names"] == ["latent_slice", "cache_in_0"]
    assert onnx_calls[1]["output_names"] == ["decoded_rgb", "cache_out_0"]

    # Verify STRONGLY_TYPED bit set and GroupNorm + conv_out locked strictly to FP32
    expected_flag = 1 << int(fake_trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    assert trt_rec["flags"] == [expected_flag, expected_flag]
    for net_layers in trt_rec["layers"]:
        by_name = {layer.name: layer for layer in net_layers}
        assert by_name["decoder.up.0.gn1"].precision == "TRT_FLOAT32"
        assert by_name["decoder.norm_out"].precision == "TRT_FLOAT32"
        assert by_name["decoder.conv_out"].precision == "TRT_FLOAT32"
        assert by_name["decoder.up.0.conv1"].precision == "TRT_HALF" or by_name["decoder.up.0.conv1"].precision == "HALF"

    # Verify atomic .plan persisted in /work/.trt_cache/{gpu_sku}_trt10.15.1.29/ and PSNR >= 58 dB
    init_plan = dec.plan_path("INIT", (640, 960))
    active_plan = dec.plan_path("ACTIVE", (640, 960))
    assert init_plan.is_file() and active_plan.is_file()
    assert "trt10.15.1.29" in str(init_plan)
    assert dec.last_psnr_db is not None and dec.last_psnr_db >= MIN_TRT_PSNR_DB

    # 3. Failing PSNR (< 58 dB) rejects .plan promotion and degrades cleanly to compiled_graph
    def _bad_runner_factory(*_args: Any) -> Any:
        class _BadRunner:
            def execute(
                self, lat: torch.Tensor, cache: list[torch.Tensor]
            ) -> tuple[torch.Tensor, list[torch.Tensor]]:
                out, nxt = _causal_decoder_slice(lat, cache)
                return torch.zeros_like(out), nxt

        return _BadRunner()

    work_bad = tmp_path / "work_bad"
    work_bad.mkdir()
    dec_bad = StatefulTrtVaeDecoder(
        backend="tensorrt_fp16",
        work_mount=work_bad,
        gpu_sku="RTX-PRO-6000_sm120",
        trt_module=fake_trt,
        onnx_export_fn=_fake_onnx_export,
        runner_factory=_bad_runner_factory,
        fallback_accelerator=VaeSiliconAccelerator(
            mode="compiled_graph",
            work_mount=work_bad,
            graph_backend=_FakeGraphBackend(),
            compile_fn=lambda fn, **_kw: fn,
        ),
    )
    out_fb = dec_bad.decode_tile_slices(
        tile_latents, _causal_decoder_slice, tile_hw=(512, 752), slice_latents=8
    )
    assert out_fb.shape == tile_latents.shape
    assert dec_bad.effective_backend == "compiled_graph"
    assert dec_bad.fallback_reason is not None and "PSNR" in dec_bad.fallback_reason
    # Corrupted .plan must NOT be promoted
    assert not dec_bad.plan_path("INIT", (512, 752)).exists()
    assert compute_psnr_db(out_fb, out_fb) == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 2. CausalMemoryCacheAdapter: INIT/ACTIVE Graphs + 2x2 Per-Tile Isolation & Parity
# ---------------------------------------------------------------------------


def test_causal_memory_cache_adapter_isolates_2x2_tiles_and_matches_eager() -> None:
    """CausalMemoryCacheAdapter preserves strict 2x2 tile isolation and numerical parity with eager."""
    mod_graph = _TinyCausalDecoder()
    mod_eager = _TinyCausalDecoder()
    adapter = CausalMemoryCacheAdapter(mod_graph)
    assert adapter.num_causal_layers == 2
    assert set(adapter.layer_names) == {"conv_in", "conv_out"}

    # Build 4 distinct tiles in a 2x2 grid with strongly contrasting intensities so any cross-tile
    # causal cache bleed is immediately detectable.
    torch.manual_seed(42)
    tiles = [
        torch.full((1, 3, 24, 8, 8), 0.10, dtype=torch.float16) + 0.02 * torch.rand((1, 3, 24, 8, 8), dtype=torch.float16),
        torch.full((1, 3, 24, 8, 8), 0.90, dtype=torch.float16) - 0.02 * torch.rand((1, 3, 24, 8, 8), dtype=torch.float16),
        torch.full((1, 3, 24, 8, 8), 0.30, dtype=torch.float16) + 0.02 * torch.rand((1, 3, 24, 8, 8), dtype=torch.float16),
        torch.full((1, 3, 24, 8, 8), 0.70, dtype=torch.float16) - 0.02 * torch.rand((1, 3, 24, 8, 8), dtype=torch.float16),
    ]

    backend = _FakeGraphBackend()
    accel = VaeSiliconAccelerator(
        mode="compiled_graph",
        graph_backend=backend,
        compile_fn=lambda fn, **_kw: fn,
    )
    outs_graph = accel.run_adapted_2x2_tiles(
        tiles, mod_graph, phase="decode", tile_hw=(640, 960), slice_latents=8
    )

    # Only 2 static graphs captured across all 4 tiles (INIT + ACTIVE), replayed 12 times total (4 * 3)
    assert accel.captured_stages_for("decode", (640, 960)) == ["ACTIVE", "INIT"]
    assert backend.captured_count == 2
    assert accel.snapshot_telemetry().graph_replays == 12

    # Compute independent eager ground truth per tile (starting from completely clean state)
    for idx, (tile, out_g) in enumerate(zip(tiles, outs_graph, strict=True)):
        CausalMemoryCacheAdapter(mod_eager).reset_tile_state()
        out_e = mod_eager(tile)
        assert torch.allclose(out_g, out_e, atol=1e-4), f"Tile {idx} diverged from isolated eager!"

    # Also verify pre-allocated fixed buffers API
    sample_state = {"conv_in": torch.ones((1, 3, 1, 8, 8), dtype=torch.float16)}
    fixed = adapter.allocate_fixed_buffers(sample_state)
    assert fixed["conv_in"].shape == (1, 3, 1, 8, 8)
    assert fixed["conv_in"].is_contiguous()


# ---------------------------------------------------------------------------
# 3. Practical-RIFE v4.25 Real IFNet PyTorch Executor & Hard Ban on v4.26 Heavy
# ---------------------------------------------------------------------------


def test_rife_v425_real_ifnet_pytorch_2x_output_and_v426_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real IFNetV425 PyTorch runs on synthetic frames -> exact 2*N output, explicit backend, v4.26 banned."""
    # Lightweight channel width for fast CPU unit execution while exercising exact IFNetV425 forward graph
    ifnet = IFNetV425(channels=(32, 24, 16, 16, 16), num_res=2).eval()
    engine = PracticalRifeV425Engine(
        device="cpu",
        batch_size=4,
        model_override=ifnet,
        enable_trt=False,
    )
    assert engine.rife_backend == "rife_v4.25_pytorch_fp32"

    # Synthetic 5-frame sequence (N=5 -> exact 2*N=10 output frames)
    n_frames = 5
    frames = torch.zeros((n_frames, 3, 64, 64), dtype=torch.float32)
    for t in range(n_frames):
        frames[t, :, 16:48, 8 + t * 4 : 32 + t * 4] = 0.75

    out_2x, manifest = engine.interpolate_sequence(
        frames,
        channels_last=False,
        decisions_path=tmp_path / "vfi_decisions.json",
    )
    assert out_2x.shape == (2 * n_frames, 3, 64, 64)
    assert torch.isfinite(out_2x).all()
    assert manifest.source_frames == n_frames
    assert manifest.output_frames == 2 * n_frames
    assert manifest.rife_backend == "rife_v4.25_pytorch_fp32"
    assert (tmp_path / "vfi_decisions.json").is_file()

    # Fallback without weights MUST explicitly report optical_flow_fallback
    fb_engine = PracticalRifeV425Engine(
        weights_path=tmp_path / "missing_flownet.pkl",
        device="cpu",
        enable_trt=False,
    )
    assert fb_engine.rife_backend == "optical_flow_fallback"

    # Hard rejection of RIFE v4.26 heavy in validator and in stage0_sync_weights
    with pytest.raises(ValueError, match="PROHIBIDO"):
        validate_rife_version_policy("rife_v4.26_heavy.pkl")

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.model_info = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Network forbidden"))  # type: ignore[attr-defined]
    fake_hf.hf_hub_download = fake_hf.model_info  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    with pytest.raises(ValueError, match="PROHIBIDO"):
        stage0_sync_weights.local(
            sync_span=False,
            sync_depth3d=False,
            sync_rife=True,
            rife_model={**RIFE_V425_DEFAULT_MODEL, "version": "rife_v4.26_heavy", "filename": "flownet_v4.26_heavy.pkl"},
        )


# ---------------------------------------------------------------------------
# 4. NebiusBackend + R2Store + SIGTERM Checkpoint + Strict DELETE Kill-Switch
# ---------------------------------------------------------------------------


def test_nebius_spot_guardrails_sigterm_r2_checkpoint_and_strict_delete_kill_switch(
    tmp_path: Path,
) -> None:
    """Nebius rejects uncapped follows_spot_price & cap > $1.35/h; SIGTERM flushes R2; Kill-Switch uses DELETE only."""
    # 1. Hard rejection of follows_spot_price without cap and max_spot_usd_h > 1.35
    with pytest.raises(ValueError, match="follows_spot_price"):
        SpotPricingPolicy(max_spot_usd_h=1.20, follows_spot_price=True)
    with pytest.raises(ValueError, match="1.35"):
        SpotPricingPolicy(max_spot_usd_h=1.40, follows_spot_price=False)
    with pytest.raises(ValueError, match="follows_spot_price"):
        NebiusInstanceSpec(
            project_id="project-e00test",
            pricing_mode="spot_capped",
            follows_spot_price=True,
            spot_policy=SpotPricingPolicy(max_spot_usd_h=1.25),
        )

    # Valid Spot Capped <= $1.35/h and On-Demand $1.80/h payloads
    spot_spec = NebiusInstanceSpec(
        project_id="project-e00test",
        pricing_mode="spot_capped",
        spot_policy=SpotPricingPolicy(max_spot_usd_h=NEBIUS_SPOT_MAX_CAP_USD_H, policy_id="policy-crs"),
    )
    spot_payload = NebiusBackend.build_instance_payload(spot_spec)
    assert spot_payload["spec"]["resources"]["preset"] == NEBIUS_GPU_PRESET
    assert spot_payload["spec"]["bootDisk"]["managedDisk"]["spec"]["sourceImageFamily"]["imageFamily"] == NEBIUS_OS_IMAGE
    assert spot_payload["spec"]["spotPricingPolicy"] == {"id": "policy-crs"}
    assert "followsSpotPrice" not in spot_payload["spec"]
    with pytest.raises(ValueError, match="politica"):
        NebiusBackend.build_instance_payload(spot_spec.model_copy(update={"spot_policy": SpotPricingPolicy()}))
    with pytest.raises(ValueError, match="finite"):
        SpotPricingPolicy(max_spot_usd_h=float("nan"))

    od_spec = NebiusInstanceSpec(project_id="project-e00test", pricing_mode="on_demand")
    assert NebiusBackend.build_instance_payload(od_spec)["spec"]["onDemand"] == {}

    # 2. Cloudflare R2Store: SHA-256 deduplication, multipart upload, atomic .part download, checkpoints
    mem_s3 = InMemoryR2S3Client()
    r2 = R2Store(
        R2Config(
            account_id="acc12345",
            access_key_id="r2_key_0001",
            secret_access_key="r2_secret_9999",
            bucket="crs-work-r2",
            multipart_threshold_bytes=1024,
            part_size_bytes=512,
        ),
        s3_client=mem_s3,
    )
    assert r2.config.egress_usd_per_gb == 0.0
    sample_file = tmp_path / "seg_0000.mp4"
    sample_file.write_bytes(b"A" * 2500)

    up1 = r2.upload_file_dedup(sample_file, "batches/bat_01/seg_0000.mp4")
    assert up1.multipart is True and up1.parts_count == 5 and up1.deduplicated is False
    up2 = r2.upload_file_dedup(sample_file, "batches/bat_01/seg_0000.mp4")
    assert up2.deduplicated is True
    assert mem_s3.multipart_count == 1  # deduplicated: never re-uploaded

    dl_path = tmp_path / "downloaded_seg_0000.mp4"
    r2.download_file_atomic("batches/bat_01/seg_0000.mp4", dl_path)
    assert dl_path.read_bytes() == sample_file.read_bytes()

    # 3. SIGTERM preemption handler atomically checkpoints completed segments to R2
    class _FakeNebiusApi:
        def __init__(self) -> None:
            self.instances = [
                {"id": "nb-inst-001", "labels": {"managed_by": "concert-remaster-studio"}},
                {"id": "nb-inst-002", "labels": {"managed_by": "concert-remaster-studio"}},
                {"id": "nb-inst-other", "labels": {"managed_by": "unrelated-team"}},
            ]
            self.disks = [
                {"id": "nb-disk-001", "labels": {"managed_by": "concert-remaster-studio"}},
                {"id": "nb-disk-002", "labels": {"managed_by": "concert-remaster-studio"}},
                {"id": "nb-disk-other", "labels": {"managed_by": "unrelated-team"}},
            ]
            self.calls: list[str] = []

        def create_instance(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {"id": "nb-inst-new", "payload": payload}

        def list_instances(self, _project_id: str) -> list[dict[str, Any]]:
            return list(self.instances)

        def delete_instance(self, instance_id: str) -> None:
            self.calls.append(f"DELETE:instance:{instance_id}")
            self.instances = [i for i in self.instances if i["id"] != instance_id]

        def stop_instance(self, _instance_id: str) -> None:
            raise AssertionError("PROHIBIDO: STOP nunca debe invocarse en Nebius Kill-Switch!")

        def list_disks(self, _project_id: str) -> list[dict[str, Any]]:
            return list(self.disks)

        def delete_disk(self, disk_id: str) -> None:
            self.calls.append(f"DELETE:disk:{disk_id}")
            self.disks = [d for d in self.disks if d["id"] != disk_id]

    fake_nb_api = _FakeNebiusApi()
    nebius = NebiusBackend(project_id="project-e00test", r2_store=r2, api_client=fake_nb_api)
    nebius.register_completed_segment("bat_concert_01", 0, {"verified_frames": 600})
    nebius.register_completed_segment("bat_concert_01", 1, {"verified_frames": 600})

    flushed = nebius.handle_sigterm_preemption(signum=int(signal.SIGTERM))
    assert len(flushed) == 2
    assert r2.list_completed_segments("bat_concert_01") == [0, 1]
    cp0 = r2.read_segment_checkpoint("bat_concert_01", 0)
    assert cp0 is not None and cp0["preemption_sigterm"] is True

    # 4. universal_kill_switch() verifies strict DELETE of Nebius instances + SSD disks AND Modal == 0
    def _fake_modal_runner(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        if cmd[:3] == ["modal", "container", "list"]:
            return 0, json.dumps([]), ""
        if cmd[:3] == ["modal", "app", "stop"]:
            return 0, "ok", ""
        return 0, "", ""

    report = universal_kill_switch(
        app_name="concert-remaster-studio-v2",
        cmd_runner=_fake_modal_runner,
        nebius_backend=nebius,
        nebius_project_id="project-e00test",
        sleep_fn=lambda _: None,
    )
    assert report.verified_zero is True
    assert report.live_containers == 0
    assert report.nebius_live_instances == 0
    assert sorted(report.nebius_deleted_instance_ids) == ["nb-inst-001", "nb-inst-002"]
    assert sorted(report.nebius_deleted_disk_ids) == ["nb-disk-001", "nb-disk-002"]
    assert all(act.startswith("DELETE:") for act in fake_nb_api.calls)
    assert not any("STOP" in act for act in fake_nb_api.calls)
    fake_nb_api.disks.append({"id": "busy-disk", "labels": {"managed_by": "concert-remaster-studio"}})
    fake_nb_api.delete_disk = lambda _disk_id: None
    disk_remains = nebius.delete_all_studio_resources(max_poll_attempts=1, sleep_fn=lambda _: None)
    assert disk_remains.nebius_live_instances == 0
    assert not disk_remains.verified_zero
    fake_nb_api.disks = [d for d in fake_nb_api.disks if d["id"] != "busy-disk"]

    # Unrelated non-studio resources untouched
    assert [i["id"] for i in fake_nb_api.instances] == ["nb-inst-other"]
    assert [d["id"] for d in fake_nb_api.disks] == ["nb-disk-other"]


# ---------------------------------------------------------------------------
# 5. DPAPI Vault + /api/vault/credentials + /api/batches/estimate Multi-Cloud Comparison
# ---------------------------------------------------------------------------


def test_vault_dpapi_nebius_r2_and_estimate_multicloud_comparison(tmp_path: Path) -> None:
    """Vault encrypts & masks Nebius/R2 secrets; /api/batches/estimate compares Modal vs Nebius."""
    settings = StudioSettings(
        app_data_dir=tmp_path / "appdata",
        session_token="adr10-m26-test-session",
        web_dist_dir=tmp_path / "web_dist_missing",
    )
    app = create_app(settings=settings)
    client = TestClient(app)
    headers = {"X-Studio-Session": settings.session_token}

    # 1. Save Nebius + R2 credentials into DPAPI Vault
    put_resp = client.put(
        "/api/vault/credentials",
        headers=headers,
        json={
            "NEBIUS_API_KEY": "nb-secret-token-987654",
            "NEBIUS_PROJECT_ID": "project-e00concert99",
            "R2_ACCOUNT_ID": "cf_acc_0123456789abcdef",
            "R2_ACCESS_KEY_ID": "r2_access_abcdef1234",
            "R2_SECRET_ACCESS_KEY": "r2_super_secret_zyxw9876",
            "R2_BUCKET": "concert-remaster-work",
        },
    )
    assert put_resp.status_code == 200
    put_data = put_resp.json()

    # GET must NEVER return plaintext secrets, only configured=True and masked suffix
    get_resp = client.get("/api/vault/credentials", headers=headers)
    assert get_resp.status_code == 200
    raw_get_text = get_resp.text
    for secret_val in (
        "nb-secret-token-987654",
        "r2_access_abcdef1234",
        "r2_super_secret_zyxw9876",
    ):
        assert secret_val not in raw_get_text

    creds = get_resp.json()["credentials"]
    assert creds["NEBIUS_API_KEY"]["configured"] is True
    assert creds["NEBIUS_API_KEY"]["masked_suffix"] == "****7654"
    assert creds["NEBIUS_PROJECT_ID"]["configured"] is True
    assert creds["R2_ACCOUNT_ID"]["configured"] is True
    assert creds["R2_ACCESS_KEY_ID"]["configured"] is True
    assert creds["R2_SECRET_ACCESS_KEY"]["configured"] is True
    assert creds["R2_SECRET_ACCESS_KEY"]["masked_suffix"] == "****9876"
    assert creds["R2_BUCKET"]["configured"] is True
    assert put_data["credentials"]["R2_BUCKET"]["configured"] is True

    # Redaction regex must scrub Nebius & R2 tokens in logs
    redacted = redact_secrets(
        "err NEBIUS_API_KEY=nb-secret-token-987654 R2_SECRET_ACCESS_KEY=r2_super_secret_zyxw9876"
    )
    assert "nb-secret-token-987654" not in redacted
    assert "r2_super_secret_zyxw9876" not in redacted

    # 2. Seed 12 synthetic library songs to verify <10 (Modal) vs >=10 (Nebius + R2) recommendation
    db = app.state.db
    song_ids: list[str] = []
    with db.write_tx() as conn:
        for i in range(12):
            aid = f"ast_concert_{i:02d}"
            song_ids.append(aid)
            conn.execute(
                """
                INSERT INTO media_assets (
                    id, file_path, filename, duration_s, width, height,
                    fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                    audio_codec, audio_channels, total_frames, segment_count_600f,
                    ai_traffic_light, ai_notes, ffprobe_json, scanned_at
                ) VALUES (?, ?, ?, 3600.0, 720, 480, 30000, 1001, '1:1', '3:2',
                          'yuv420p10le', 'ffv1', 'pcm_s24le', 2, 7192, 12, 'VERDE',
                          'Test track', '{}', '2026-12-09T00:00:00Z')
                """,
                (aid, f"C:/tmp/track_{i:02d}.mkv", f"track_{i:02d}.mkv"),
            )

    # Three hours stay on Modal.
    est_short = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": song_ids[:3],
            "cloud_provider": "modal",
            "vae_decoder_backend": "tensorrt_fp16",
            "max_usd_cap": 50.0,
        },
    )
    assert est_short.status_code == 200
    short_data = est_short.json()
    assert short_data["cloud_provider"] == "modal"
    assert short_data["vae_decoder_backend"] == "tensorrt_fp16"
    comp_short = short_data["cloud_comparison"]
    assert comp_short["recommended_provider"] == "modal"
    assert comp_short["modal"]["estimated_usd"] > 0
    assert comp_short["nebius_ondemand"]["hourly_rate_usd"] == pytest.approx(1.80)
    assert comp_short["nebius_spot_capped"]["hourly_rate_usd"] == pytest.approx(1.35)

    # Twelve hours qualify for the archive comparison.
    est_full = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": song_ids,
            "cloud_provider": "nebius_spot_capped",
            "vae_decoder_backend": "tensorrt_fp16",
            "max_usd_cap": 50.0,
        },
    )
    assert est_full.status_code == 200
    full_data = est_full.json()
    comp_full = full_data["cloud_comparison"]
    assert comp_full["recommended_provider"] == "nebius_spot_capped"
    assert comp_full["nebius_spot_capped"]["estimated_usd"] < comp_full["nebius_ondemand"]["estimated_usd"]
    assert comp_full["nebius_ondemand"]["estimated_usd"] < comp_full["modal"]["estimated_usd"]
    assert comp_full["nebius_spot_capped"]["savings_vs_modal_usd"] > 0.0

    # Persist cloud_provider & vae_decoder_backend in POST /api/batches
    create_resp = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Concierto Completo Nebius + TRT",
            "asset_ids": song_ids[:2],
            "cloud_provider": "nebius_ondemand",
            "vae_decoder_backend": "tensorrt_fp16",
            "max_usd_cap": 50.0,
            "dispatch_cloud": False,
        },
    )
    rejected = client.post(
        "/api/batches",
        headers=headers,
        json={"name": "Nebius real", "asset_ids": song_ids[:1], "cloud_provider": "nebius_spot_capped", "dispatch_cloud": True},
    )
    assert rejected.status_code == 409
    assert rejected.json()["code"] == "NEBIUS_DISPATCH_UNAVAILABLE"
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["cloud_provider"] == "nebius_ondemand"
    assert created["vae_decoder_backend"] == "tensorrt_fp16"


def test_zero_inference_mode_ast_across_new_adr10_modules() -> None:
    """AST static check: ZERO @torch.inference_mode() in all Milestone 2.6 modules."""
    for rel in (
        "core/vsr_cloud/vae_accelerator.py",
        "core/vsr_cloud/trt_vae_decoder.py",
        "core/color_and_vfi/vfi_rife.py",
        "core/vsr_cloud/providers/r2_store.py",
        "core/vsr_cloud/providers/nebius_backend.py",
    ):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "inference_mode":
                raise AssertionError(f"Prohibited torch.inference_mode() found in {rel}")


def test_pinned_comfy_adapter_restores_only_explicit_tile_state() -> None:
    class Cache:
        def __init__(self) -> None:
            self.plain: dict[Any, torch.Tensor] = {}
            self.packed: dict[Any, Any] = {}
            self._rings: dict[Any, Any] = {}

        def free(self) -> None:
            self.plain.clear()

    class Native(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = nn.Identity()

        def _decode(self, x: torch.Tensor, *, memory_state: str, memory_cache: Any, tail_frames: Any) -> torch.Tensor:
            prior = memory_cache.plain.get(self.decoder)
            assert (prior is None) == (memory_state == "init")
            memory_cache.plain[self.decoder] = x[:, :, -1:]
            return x if prior is None else x + prior

    native = Native()
    vae_module = types.SimpleNamespace(
        CausalMemoryCache=Cache,
        MemoryState=types.SimpleNamespace(INITIALIZING="init", ACTIVE="active"),
    )
    decode = make_comfy_causal_slice(native, vae_module, phase="decode")
    tile_a = torch.full((1, 1, 8, 2, 2), 2.0)
    tile_b = torch.full_like(tile_a, 7.0)
    init_a, a_state = decode(tile_a, [])
    init_b, b_state = decode(tile_b, [])
    assert torch.equal(init_a, tile_a) and torch.equal(init_b, tile_b)
    assert torch.equal(decode(tile_a, a_state)[0], tile_a * 2)
    assert torch.equal(decode(tile_b, b_state)[0], tile_b * 2)


def test_trt_fallback_degrades_to_compiled_before_eager_with_slice2_workspace_and_monitor_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TRT uses temporal_slice=2, workspace <= 8 GiB, fast abort < 15s -> compiled (not eager), and Monitor shows real backend."""
    import time

    # 1. Default policy checks: temporal_slice=2, workspace <= 8 GiB, timeout < 15s
    assert DEFAULT_TRT_DECODE_TEMPORAL_SLICE == 2
    assert MAX_TRT_WORKSPACE_BYTES == 8 * (1024 ** 3)
    assert DEFAULT_TRT_BUILD_TIMEOUT_S < 15.0

    with pytest.raises(ValueError, match="8 GiB"):
        StatefulTrtVaeDecoder(
            backend="tensorrt_fp16",
            work_mount=tmp_path,
            workspace_limit_bytes=MAX_TRT_WORKSPACE_BYTES + 1,
        )

    # 2. Verify ONNX export enforces temporal_slice <= 2 and builder sets workspace <= 8 GiB
    workspace_limits_set: list[tuple[Any, int]] = []
    exported_shapes: list[tuple[int, ...]] = []

    class _MemPool:
        WORKSPACE = "WORKSPACE"

    class _CfgWithWorkspace:
        def __init__(self) -> None:
            self.builder_optimization_level = 3

        def set_memory_pool_limit(self, pool: Any, limit: int) -> None:
            workspace_limits_set.append((pool, int(limit)))

    fake_trt, _rec = _make_fake_trt_module(PINNED_TENSORRT_VERSION)
    fake_trt.MemoryPoolType = _MemPool
    orig_builder_cls = fake_trt.Builder

    class _WorkspaceBuilder(orig_builder_cls):  # type: ignore[misc,valid-type]
        def create_builder_config(self) -> _CfgWithWorkspace:
            return _CfgWithWorkspace()

    fake_trt.Builder = _WorkspaceBuilder

    def _recording_onnx_export(
        _model: nn.Module,
        args: tuple[Any, ...],
        out_path: str,
        **_kwargs: Any,
    ) -> None:
        exported_shapes.append(tuple(args[0].shape))
        Path(out_path).write_bytes(b"ONNX_SLICE2")

    def _slice_fn(
        x_lat: torch.Tensor, cache_in: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        prev = cache_in[0] if cache_in else x_lat[:, :, :1]
        out = (0.85 * x_lat.float() + 0.15 * prev.mean(dim=2, keepdim=True).float()).to(dtype=x_lat.dtype)
        return out, [x_lat[:, :, -1:].clone()]

    def _ok_runner(*_args: Any) -> Any:
        class _R:
            def execute(
                self, lat: torch.Tensor, cache: list[torch.Tensor]
            ) -> tuple[torch.Tensor, list[torch.Tensor]]:
                return _slice_fn(lat, cache)

        return _R()

    work_ok = tmp_path / "work_ok"
    work_ok.mkdir()
    dec_ok = StatefulTrtVaeDecoder(
        backend="tensorrt_fp16",
        work_mount=work_ok,
        gpu_sku="RTX-PRO-6000_sm120",
        trt_module=fake_trt,
        onnx_export_fn=_recording_onnx_export,
        runner_factory=_ok_runner,
    )

    # Attempting ONNX export with slice=8 must be rejected immediately
    with pytest.raises(ValueError, match="temporal_slice <= 2"):
        dec_ok.export_decoder_onnx(
            _slice_fn,
            stage="INIT",
            tile_hw=(640, 960),
            sample_latent=torch.rand((1, 16, 8, 8, 8), dtype=torch.float16),
            phase="decode",
        )

    # Passing an 8-latent tile to decode_tile_slices clamps to temporal_slice=2
    tile_8lat = torch.rand((1, 16, 8, 8, 8), dtype=torch.float16)
    out_ok = dec_ok.decode_tile_slices(tile_8lat, _slice_fn, tile_hw=(640, 960), slice_latents=8)
    assert out_ok.shape == tile_8lat.shape
    assert exported_shapes == [(1, 16, 2, 8, 8), (1, 16, 2, 8, 8)]
    assert workspace_limits_set and all(lim <= MAX_TRT_WORKSPACE_BYTES for _, lim in workspace_limits_set)

    # 3. Stalled TRT builder aborts fast (< timeout), releases VRAM, and degrades FIRST to compiled (NOT eager)
    empty_cache_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))

    slow_trt, _ = _make_fake_trt_module(PINNED_TENSORRT_VERSION)
    slow_base_builder = slow_trt.Builder

    class _SlowBuilder(slow_base_builder):  # type: ignore[misc,valid-type]
        def build_serialized_network(self, _net: Any, _cfg: Any) -> bytes:
            time.sleep(1.5)
            return b"TOO_LATE"

    slow_trt.Builder = _SlowBuilder
    compile_calls: list[str] = []

    def _track_compile(fn: Callable[..., Any], **kw: Any) -> Callable[..., Any]:
        compile_calls.append(str(kw.get("mode")))
        return fn

    work_fb = tmp_path / "work_fb"
    work_fb.mkdir()
    dec_fb = StatefulTrtVaeDecoder(
        backend="tensorrt_fp16",
        work_mount=work_fb,
        gpu_sku="RTX-PRO-6000_sm120",
        build_timeout_s=0.15,
        trt_module=slow_trt,
        onnx_export_fn=_recording_onnx_export,
        fallback_accelerator=VaeSiliconAccelerator(
            mode="compiled",
            work_mount=work_fb,
            compile_fn=_track_compile,
        ),
    )

    t_start = time.monotonic()
    out_compiled_fb = dec_fb.decode_tile_slices(tile_8lat, _slice_fn, tile_hw=(640, 960), slice_latents=8)
    elapsed_fb = time.monotonic() - t_start
    assert out_compiled_fb.shape == tile_8lat.shape
    assert elapsed_fb < 1.0  # aborted fast well below the 1.5s stalled builder
    assert len(empty_cache_calls) >= 1
    assert compile_calls == ["default"]
    assert dec_fb.requested_backend == "tensorrt_fp16"
    assert dec_fb.effective_backend == "compiled"  # degraded FIRST to compiled, NOT eager!
    assert dec_fb.fallback_reason is not None and "compiled" in dec_fb.fallback_reason.lower()

    # 4. If compiled ALSO fails, then and only then degrade to eager and report eager truthfully
    def _broken_compile(_fn: Any, **_kw: Any) -> Any:
        raise RuntimeError("Inductor compile failed after TRT abort")

    dec_eager_fb = StatefulTrtVaeDecoder(
        backend="tensorrt_fp16",
        work_mount=work_fb,
        gpu_sku="RTX-PRO-6000_sm120",
        build_timeout_s=0.1,
        trt_module=slow_trt,
        onnx_export_fn=_recording_onnx_export,
        fallback_accelerator=VaeSiliconAccelerator(
            mode="compiled",
            work_mount=work_fb,
            compile_fn=_broken_compile,
        ),
    )
    out_eager = dec_eager_fb.decode_tile_slices(tile_8lat, _slice_fn, tile_hw=(512, 752), slice_latents=8)
    assert out_eager.shape == tile_8lat.shape
    assert dec_eager_fb.requested_backend == "tensorrt_fp16"
    assert dec_eager_fb.effective_backend == "eager"

    # 5. Monitor / Orchestrator telemetry must report real requested -> executed backend
    tel_degraded = resolve_decoder_backend_telemetry(
        {
            "vae_accel_mode": "compiled",
            "vae_decoder_backend_requested": "tensorrt_fp16",
            "vae_decoder_backend": "compiled",
        }
    )
    assert tel_degraded["vae_decoder_backend_requested"] == "tensorrt_fp16"
    assert tel_degraded["vae_decoder_backend"] == "compiled"
    assert tel_degraded["vae_decoder_backend_display"] == "tensorrt_fp16 -> compiled"

    # Even if an older worker reported compiled_graph with no captured graphs while accel ran compiled/eager:
    tel_stale = resolve_decoder_backend_telemetry(
        {
            "vae_accel_mode": "eager",
            "vae_decoder_backend": "compiled_graph",
            "graphs_captured": [],
        },
        batch_requested_backend="tensorrt_fp16",
    )
    assert tel_stale["vae_decoder_backend_requested"] == "tensorrt_fp16"
    assert tel_stale["vae_decoder_backend"] == "eager"
    assert tel_stale["vae_decoder_backend_display"] == "tensorrt_fp16 -> eager"

    # Verify /api/batches/{id} returns real decoder backend display for MonitorPanel
    settings = StudioSettings(
        app_data_dir=tmp_path / "studio_mon",
        session_token="tok-monitor-dec",
        web_dist_dir=tmp_path / "web_missing",
    )
    app = create_app(settings=settings, orchestrator_kwargs={"auto_watch": False})
    db = app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES (
                'ast_mon_1', 'C:/tmp/mon.mkv', 'mon.mkv', 60.0, 720, 480,
                30000, 1001, '8:9', '4:3', 'yuv420p10le', 'ffv1',
                'flac', 2, 1800, 3, 'VERDE', 'OK', '{}', '2026-12-10T00:00:00Z'
            )
            """
        )
    with TestClient(app) as client:
        hdrs = {"X-Studio-Session": "tok-monitor-dec"}
        created = client.post(
            "/api/batches",
            headers=hdrs,
            json={
                "name": "Canario Monitor TRT->Compiled",
                "asset_ids": ["ast_mon_1"],
                "vae_accel_mode": "compiled",
                "vae_decoder_backend": "tensorrt_fp16",
                "dispatch_cloud": False,
            },
        )
        assert created.status_code == 201
        batch_id = created.json()["id"]
        song_id = created.json()["songs"][0]["id"]
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE songs SET telemetry_json = ? WHERE id = ?",
                (
                    json.dumps(
                        {
                            "vae_accel_mode": "compiled",
                            "vae_decoder_backend_requested": "tensorrt_fp16",
                            "vae_decoder_backend": "compiled",
                            "trt_fallback_reason": "TRT builder timeout -> compiled",
                        }
                    ),
                    song_id,
                ),
            )
        detail = client.get(f"/api/batches/{batch_id}", headers=hdrs)
        assert detail.status_code == 200
        song_tel = detail.json()["songs"][0]["telemetry"]
        assert song_tel["vae_decoder_backend_requested"] == "tensorrt_fp16"
        assert song_tel["vae_decoder_backend"] == "compiled"
        assert song_tel["vae_decoder_backend_display"] == "tensorrt_fp16 -> compiled"
