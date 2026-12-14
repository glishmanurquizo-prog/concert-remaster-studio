import { useMemo } from "react";
import type { CloudProviderState, MultiCloudProviderId } from "../types/studio";

const GPU_PROVIDER_IDS: ReadonlySet<MultiCloudProviderId> = new Set([
  "modal",
  "lightning",
  "cerebrium",
]);

export interface MultiCloudProviderAlert {
  provider_id: MultiCloudProviderId;
  reason: "expired" | "expiring_soon" | "cap_high";
  label: string;
}

export interface MultiCloudSummary {
  byId: Partial<Record<MultiCloudProviderId, CloudProviderState>>;
  gpuProviders: CloudProviderState[];
  enabledGpuProviders: CloudProviderState[];
  usableGpuBalanceUsd: number;
  totalUsableBalanceUsd: number;
  expiringSoonProviders: CloudProviderState[];
  highCapProviders: CloudProviderState[];
  alerts: MultiCloudProviderAlert[];
  alertCount: number;
  hasCriticalExpired: boolean;
}

export function computeProviderCapRatio(p: CloudProviderState): number {
  const capRef = p.hard_cap_usd > 0 ? p.hard_cap_usd : p.credits_total_usd;
  if (capRef <= 0) return 0;
  return Math.min(1, Math.max(0, p.credits_used_usd / capRef));
}

export function computeUsableBalance(p: CloudProviderState): number {
  if (!p.enabled || p.expired) return 0;
  const remaining = Math.max(0, Number(p.credits_remaining_usd ?? 0));
  if (p.hard_cap_usd > 0) {
    const capRemaining = Math.max(0, p.hard_cap_usd - Number(p.credits_used_usd ?? 0));
    return Math.min(remaining, capRemaining);
  }
  return remaining;
}

export function useMultiCloudSummary(providers: CloudProviderState[]): MultiCloudSummary {
  return useMemo(() => {
    const byId: Partial<Record<MultiCloudProviderId, CloudProviderState>> = {};
    const gpuProviders: CloudProviderState[] = [];
    const enabledGpuProviders: CloudProviderState[] = [];
    const expiringSoonProviders: CloudProviderState[] = [];
    const highCapProviders: CloudProviderState[] = [];
    const alerts: MultiCloudProviderAlert[] = [];

    let usableGpuBalanceUsd = 0;
    let totalUsableBalanceUsd = 0;
    let hasCriticalExpired = false;

    for (const p of providers) {
      byId[p.provider_id] = p;
      const isGpu = GPU_PROVIDER_IDS.has(p.provider_id);
      if (isGpu) {
        gpuProviders.push(p);
        if (p.enabled) enabledGpuProviders.push(p);
      }

      const usable = computeUsableBalance(p);
      totalUsableBalanceUsd += usable;
      if (isGpu) usableGpuBalanceUsd += usable;

      if (!p.enabled) continue;

      if (p.expired) {
        hasCriticalExpired = true;
        expiringSoonProviders.push(p);
        alerts.push({
          provider_id: p.provider_id,
          reason: "expired",
          label: `${p.provider_id.toUpperCase()} vencido`,
        });
      } else if (p.days_to_expiration !== null && p.days_to_expiration <= 14) {
        expiringSoonProviders.push(p);
        alerts.push({
          provider_id: p.provider_id,
          reason: "expiring_soon",
          label: `${p.provider_id.toUpperCase()} vence en ${p.days_to_expiration}d`,
        });
      }

      const capRatio = computeProviderCapRatio(p);
      if (capRatio >= 0.85) {
        highCapProviders.push(p);
        alerts.push({
          provider_id: p.provider_id,
          reason: "cap_high",
          label: `${p.provider_id.toUpperCase()} al ${Math.round(capRatio * 100)}% del tope`,
        });
      }
    }

    const alertedProviderIds = new Set(alerts.map((a) => a.provider_id));

    return {
      byId,
      gpuProviders,
      enabledGpuProviders,
      usableGpuBalanceUsd,
      totalUsableBalanceUsd,
      expiringSoonProviders,
      highCapProviders,
      alerts,
      alertCount: alertedProviderIds.size,
      hasCriticalExpired,
    };
  }, [providers]);
}
