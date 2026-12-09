-- Concert Remaster Studio v2.0 — Initial SQLite WAL Schema (ADR-07)

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cloud_rates_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS presets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    is_builtin INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS custom_finish_presets (
    preset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    base_preset TEXT NOT NULL,
    overrides_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    duration_s REAL NOT NULL DEFAULT 0.0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    fps_num INTEGER NOT NULL DEFAULT 30000,
    fps_den INTEGER NOT NULL DEFAULT 1001,
    sar TEXT NOT NULL DEFAULT '1:1',
    dar TEXT NOT NULL DEFAULT '16:9',
    pix_fmt TEXT NOT NULL DEFAULT 'unknown',
    codec_name TEXT NOT NULL DEFAULT 'unknown',
    audio_codec TEXT NOT NULL DEFAULT 'none',
    audio_channels INTEGER NOT NULL DEFAULT 0,
    total_frames INTEGER NOT NULL DEFAULT 0,
    segment_count_600f INTEGER NOT NULL DEFAULT 0,
    ai_traffic_light TEXT NOT NULL DEFAULT 'AMARILLO',
    ai_notes TEXT NOT NULL DEFAULT '',
    ffprobe_json TEXT NOT NULL DEFAULT '{}',
    source_type TEXT NOT NULL DEFAULT 'LOCAL',
    remote_path TEXT,
    staged_local_path TEXT,
    scanned_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    preset_id TEXT,
    status TEXT NOT NULL,
    max_usd_cap REAL NOT NULL DEFAULT 10.0,
    max_daily_usd REAL NOT NULL DEFAULT 25.0,
    estimated_usd REAL NOT NULL DEFAULT 0.0,
    buffered_usd REAL NOT NULL DEFAULT 0.0,
    actual_usd REAL NOT NULL DEFAULT 0.0,
    budget_override_ack INTEGER NOT NULL DEFAULT 0,
    kill_switch_frozen INTEGER NOT NULL DEFAULT 0,
    cinema_finish_preset TEXT NOT NULL DEFAULT 'Archival Puro (Bypass 100%)',
    cinema_finish_base_preset TEXT,
    cinema_finish_overrides_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (preset_id) REFERENCES presets(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS songs (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    status TEXT NOT NULL,
    temporal_policy TEXT NOT NULL DEFAULT '29.97p',
    enable_rife_vfi INTEGER NOT NULL DEFAULT 0,
    total_segments INTEGER NOT NULL DEFAULT 0,
    completed_segments INTEGER NOT NULL DEFAULT 0,
    estimated_usd REAL NOT NULL DEFAULT 0.0,
    actual_usd REAL NOT NULL DEFAULT 0.0,
    output_mkv_path TEXT,
    output_mp4_path TEXT,
    canary_start_sec REAL NOT NULL DEFAULT 0.0,
    qa_report_path TEXT,
    telemetry_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE,
    FOREIGN KEY (asset_id) REFERENCES media_assets(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    song_id TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    segment_index INTEGER NOT NULL,
    status TEXT NOT NULL,
    slot_index INTEGER,
    modal_call_id TEXT,
    worker_gpu TEXT DEFAULT 'RTX-PRO-6000',
    useful_frames INTEGER NOT NULL DEFAULT 600,
    started_at TEXT,
    finished_at TEXT,
    elapsed_s REAL,
    error_message TEXT,
    FOREIGN KEY (song_id) REFERENCES songs(id) ON DELETE CASCADE,
    FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cost_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT,
    song_id TEXT,
    segment_id TEXT,
    provider TEXT NOT NULL,
    stage TEXT NOT NULL,
    usd_amount REAL NOT NULL,
    duration_s REAL NOT NULL DEFAULT 0.0,
    meta_json TEXT NOT NULL DEFAULT '{}',
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    tag TEXT NOT NULL DEFAULT 'SYSTEM',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_songs_batch_id ON songs(batch_id);
CREATE INDEX IF NOT EXISTS idx_segments_song_id ON segments(song_id);
CREATE INDEX IF NOT EXISTS idx_segments_batch_id ON segments(batch_id);
CREATE INDEX IF NOT EXISTS idx_segments_modal_call_id ON segments(modal_call_id);
CREATE INDEX IF NOT EXISTS idx_cost_ledger_recorded_at ON cost_ledger(recorded_at);
CREATE INDEX IF NOT EXISTS idx_app_events_type ON app_events(event_type);
