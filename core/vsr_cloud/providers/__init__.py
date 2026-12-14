"""ADR-10 Phase C Multi-Cloud Arbitrage Providers (Nebius AI Cloud + Cloudflare R2)."""

from core.vsr_cloud.providers.nebius_backend import (
    NEBIUS_GPU_PRESET,
    NEBIUS_ONDEMAND_USD_H,
    NEBIUS_OS_IMAGE,
    NEBIUS_SPOT_MAX_CAP_USD_H,
    NebiusApiClientProtocol,
    NebiusBackend,
    NebiusInstanceSpec,
    NebiusPricingMode,
    NebiusRestClient,
    NebiusTeardownReport,
    SpotPricingPolicy,
)
from core.vsr_cloud.providers.r2_store import (
    InMemoryR2S3Client,
    R2Config,
    R2Store,
    R2UploadResult,
    S3ClientProtocol,
    compute_file_sha256,
)

from .base import CloudWorkerProvider
from .cerebrium_provider import CerebriumProvider
from .lightning_provider import LightningProvider
from .modal_provider import ModalProvider

__all__ = [
    "CloudWorkerProvider",
    "CerebriumProvider",
    "LightningProvider",
    "ModalProvider",
    "InMemoryR2S3Client",
    "NEBIUS_GPU_PRESET",
    "NEBIUS_ONDEMAND_USD_H",
    "NEBIUS_OS_IMAGE",
    "NEBIUS_SPOT_MAX_CAP_USD_H",
    "NebiusApiClientProtocol",
    "NebiusBackend",
    "NebiusInstanceSpec",
    "NebiusPricingMode",
    "NebiusRestClient",
    "NebiusTeardownReport",
    "R2Config",
    "R2Store",
    "R2UploadResult",
    "S3ClientProtocol",
    "SpotPricingPolicy",
    "compute_file_sha256",
]
