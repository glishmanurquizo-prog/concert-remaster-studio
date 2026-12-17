import type {
  CloudProviderState,
  CloudProviderUpdatePayload,
  MultiCloudProviderId,
  SongSubtitlesResponse,
  SubtitleGenerateRequest,
  VaultStatusResponse,
} from "../types/studio";

const SESSION_STORAGE_KEY = "crs_studio_session_token";

let cachedToken = "";

export function initSessionToken(): string {
  if (cachedToken) return cachedToken;

  const params = new URLSearchParams(window.location.search);
  const fromUrl = params.get("token");
  if (fromUrl) {
    cachedToken = fromUrl;
    sessionStorage.setItem(SESSION_STORAGE_KEY, fromUrl);
    params.delete("token");
    const nextSearch = params.toString();
    const cleanUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
    window.history.replaceState({}, "", cleanUrl);
    return cachedToken;
  }

  const stored = sessionStorage.getItem(SESSION_STORAGE_KEY);
  if (stored) {
    cachedToken = stored;
    return cachedToken;
  }
  return "";
}

export class ApiError extends Error {
  status: number;
  body: Record<string, unknown>;

  constructor(status: number, body: Record<string, unknown>) {
    super(String(body.detail ?? `Error HTTP ${status}`));
    this.status = status;
    this.body = body;
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const token = initSessionToken();
  const headers = new Headers(options.headers);
  headers.set("X-Studio-Session", token);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(path, {
    ...options,
    headers,
  });

  const data = (await response.json().catch(() => ({}))) as Record<string, unknown>;
  if (!response.ok) {
    throw new ApiError(response.status, data);
  }
  return data as T;
}

export async function apiFetchBlob(
  path: string,
  signal?: AbortSignal
): Promise<Blob> {
  const { blob } = await apiFetchBlobWithHeaders(path, signal);
  return blob;
}

export async function apiFetchBlobWithHeaders(
  path: string,
  signal?: AbortSignal
): Promise<{ blob: Blob; headers: Headers }> {
  const token = initSessionToken();
  const headers = new Headers();
  headers.set("X-Studio-Session", token);

  const response = await fetch(path, {
    method: "GET",
    headers,
    signal,
  });

  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as Record<string, unknown>;
    throw new ApiError(response.status, body);
  }
  return { blob: await response.blob(), headers: response.headers };
}

export function buildWebSocketUrl(lastSeq: number): string {
  const token = initSessionToken();
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/studio?last_seq=${lastSeq}&token=${encodeURIComponent(token)}`;
}

export async function fetchCloudProviders(): Promise<CloudProviderState[]> {
  return apiRequest<CloudProviderState[]>("/api/cloud/providers");
}

export async function updateCloudProvider(
  providerId: MultiCloudProviderId,
  payload: CloudProviderUpdatePayload
): Promise<CloudProviderState> {
  return apiRequest<CloudProviderState>(
    `/api/cloud/providers/${encodeURIComponent(providerId)}`,
    {
      method: "PUT",
      body: JSON.stringify(payload),
    }
  );
}

export async function updateVaultCredentials(
  payload: Record<string, string | null | undefined>
): Promise<VaultStatusResponse> {
  return apiRequest<VaultStatusResponse>("/api/vault/credentials", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export async function fetchSongSubtitles(
  songId: string
): Promise<SongSubtitlesResponse> {
  return apiRequest<SongSubtitlesResponse>(
    `/api/songs/${encodeURIComponent(songId)}/subtitles`
  );
}

export async function generateSongSubtitles(
  songId: string,
  payload: SubtitleGenerateRequest
): Promise<SongSubtitlesResponse> {
  return apiRequest<SongSubtitlesResponse>(
    `/api/songs/${encodeURIComponent(songId)}/subtitles`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}
