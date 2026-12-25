---
id: 160
title: Encrypted L3 NVMe KV disk cache (keyed Merkle lookup, streaming AEAD, no_disk_cache for --private sessions)
status: CLOSED
priority: high
area: serve
target: l3-crypto
depends: 161
created: 2026-12-25
---

## Description

### Motivation & Goals

Paired with `tau #32` (encrypted-at-rest session vault).
Currently Neutrino's L3 NVMe cold stores persist session data in cleartext under `--kv-disk-dir`:
- **NemoChonk** (`src/nemochonk/disk_cache.zig`): stores the raw `tokens: []u32` array in cleartext immediately after the 104-byte `.nckv` header — allowing trivial full-text reconstruction of conversations from disk.
- **Qwen4** (`src/serve/disk_cache.zig`): stores KV + `idx_k` + `RecurrentSnapshot` blobs in cleartext on NVMe.

Goal: encrypt L3 NVMe KV cold stores **without sacrificing fast startup (`open() < 10 ms`) or instant L3 reloads (`~1 s` for long contexts)**, and provide a hard `no_disk_cache` opt-out for ephemeral `--private` sessions.

### Proposed Architecture & Neutrino ↔ Tau Contract (aligned with `tau #32`)

#### 1. Key Derivation & Identity (`tau` → `neutrino`)
- `tau` derives 32-byte L3 keys via `HKDF-SHA256` (never sends `MK` directly to Neutrino):
  - Vault key: `KV_KEY = HKDF-SHA256(ikm = MK, salt = "neutrino-l3-kv-v1", info = "vault")`, `key_id = "vault:" ++ hex(SHA256(KV_KEY)[0..8])`.
  - Optional standalone session key: `KV_KEY_S = HKDF-SHA256(ikm = DEK_session, salt = "neutrino-l3-kv-v1", info = sid)`, `key_id = "sess:" ++ hex(SHA256(KV_KEY_S)[0..8])`.
- Neutrino treats `key_id` as an opaque ASCII string (`1..64` chars `[a-zA-Z0-9._:-]`; defaults to `"default"` if omitted).

#### 2. Daemon-Scoped `KeyRing` & Key Control Endpoints
- `KeyRing` lives at daemon level (`ModelManagerBackend` or standalone server root) and **survives LLM `unload`, `idle_unload_s`, and `nemochonk` ↔ `qwen4` ↔ `glimmer` hot-swaps**.
- Protected by standard control-plane guards (`isAllowedControlOrigin` + Bearer `api_key` when configured). **Raw key material / request bodies are never logged** (even at `debug` or on parse errors) and are wiped with `std.crypto.secureZero` on lock/deinit.
- **`POST /v1/cache/key`** (idempotent unlock/register):
  - Request: `{"key_b64": "<base64 of 32 bytes>", "key_id": "vault:0123456789abcdef"}` (`key_id` optional, default `"default"`). Non-32-byte keys → `400 Bad Request`.
  - Triggers fast `< 50 ms` indexing of previously locked encrypted L3 files matching `key_id` on the active model (and auto-attaches to future loaded models).
  - Response `200 OK`: `{"status": "unlocked", "key_id": "...", "keys_loaded": 1, "indexed_entries": 12}`.
- **`DELETE /v1/cache/key`** (optional `?key_id=<id>`, else all keys):
  - Drops in-memory index entries for locked key(s) (preserving encrypted files on NVMe) and zeroizes key bytes in RAM.
  - Response `200 OK`: `{"status": "locked", "keys_loaded": 0, "entries_dropped": 12}`.
- **`GET /v1/cache/key`** (never returns key bytes; lets `tau` detect daemon restarts):
  - Response `200 OK`: `{"kv_encryption": true, "require_key": false, "keys_loaded": 1, "key_ids": ["vault:..."]}`.
- **Startup flags**: `--kv-key-fd <fd>` (loads 32 raw or base64 bytes as `"default"` key) and `--kv-require-key` (hard-forbids any cleartext L3 NVMe writes).

#### 3. Per-Request / Per-Session Privacy Fields (top-level JSON)
Supported on `POST /v1/chat/completions`, `POST /v1/completions`, and `POST /v1/sessions` (matching `cache_namespace` / `cache_policy` placement):
- `no_disk_cache: bool` (default `false`): keeps full VRAM + L2 RAM caching active for `--private` sessions while strictly guaranteeing **0 bytes read/written on L3 NVMe** (takes precedence over `kv_key_id`).
- `kv_key_id: ?string` (default `null`):
  - **When set (`encrypted` mode)**:
    - Key loaded in `KeyRing` → keyed Merkle lookup + streaming `Aegis256` L3 I/O.
    - Key missing (e.g. `neutrino.service` restarted) → **NEVER falls back to cleartext L3**; skips L3 NVMe (RAM-only for this turn) and emits response header `X-Neutrino-Kv-Key-Status: missing` so `tau` immediately re-pushes `POST /v1/cache/key` (or returns `423 Locked` when `kv_key_strict: true`).
  - **When `null` and `no_disk_cache: false` (`plain` / legacy mode)**:
    - Uses `"default"` key if loaded; otherwise cleartext L3 unless `--kv-require-key` is active (in which case L3 writes are skipped).

#### 4. Streaming AEAD Format & Safe Boot (`open()` Invariant)
- Implemented once in [`src/l3_cache/`](file:///home/vsidot/dev/perso/zig/neutrino/src/l3_cache/root.zig) (`crypto.zig` using hardware-accelerated `std.crypto.aead.aegis.Aegis256`, chunked `64 KiB` streaming AEAD with chunk-index + header AAD) and shared across `CheckpointStore` (NemoChonk + Muse-Glimmer) and `DiskCache` (Qwen4).
- Distinct encrypted magics (`NL3E0001` for `CheckpointStore`, `NKVE0001` / `NKSE0001` for Qwen4 `DiskCache`) carry only `schema_fp` + `key_id_hash` + nonces/sizes in the outer header; **all NemoChonk/Glimmer `tokens: []u32`, metadata, and bulk KV/GDP/snapshot payloads are AEAD-encrypted**.
- **Boot safety**: `open()` before `POST /v1/cache/key` **never deletes** valid encrypted files whose `key_id` is not yet unlocked; they remain tracked as `locked_entries` (counted toward `max_bytes`) until unlocked or LRU-evicted. Only genuinely corrupt files or AEAD authentication failures under a matching loaded key are unlinked.

#### 5. Capability & Telemetry Surface
- `GET /v1/capabilities` exposes `"kv_encryption": true` and `"no_disk_cache": true`.
- `GET /v1/cache/stats` exposes `encrypted_entries`, `locked_entries`, `keys_loaded`, and `require_key` under `disk`.

### Acceptance Criteria

- [x] `no_disk_cache: true` prevents any L3 NVMe disk write for Qwen4 (`src/serve/disk_cache.zig`), NemoChonk, and Muse-Glimmer (`src/l3_cache/checkpoint_store.zig`) while preserving VRAM/L2 RAM prefix speed.
- [x] Encrypted L3 format (`NL3E0001` / `NKVE0001` / `NKSE0001`) encrypts NemoChonk/Glimmer `tokens` + metadata + KV/GDP blobs and Qwen4 Merkle blocks + `RecurrentSnapshot` with streaming `Aegis256` (`std.crypto`) and verifies authenticity on load (tampered bytes cleanly fall back to prefill).
- [x] Booting before `POST /v1/cache/key` preserves locked encrypted files untouched (`locked_entries`) and indexes them in `< 50 ms` on unlock; `KeyRing` survives daemon model hot-swaps (`ModelManagerBackend`); missing `kv_key_id` never falls back to cleartext (`X-Neutrino-Kv-Key-Status: missing` / `423` with `kv_key_strict: true`).
- [x] `open()` startup remains `< 50 ms` for typical cache dirs and L3 reload overhead stays `< 15%` vs unencrypted NVMe reads.
- [x] `DELETE /v1/cache/key` zeroizes key material in RAM (`std.crypto.secureZero`), drops unlocked index entries, and blocks encrypted L3 reads until re-unlocked.
- [x] Unit tests with `std.testing.allocator` (zero leaks) verifying round-trip, wrong-key rejection, tamper detection, locked-boot preservation + unlock re-index, `KeyRing` hot-swap persistence, and `no_disk_cache` zero-file guarantee.

## Log

- 2026-12-25 created (OPEN) — paired with `tau #32`
- 2026-12-25 depends -> 161
- 2026-12-25 OPEN -> CLOSED: Implemented streaming Aegis256 L3 NVMe KV encryption (NL3E0001/NKVE0001/NKSE0001), daemon-scoped KeyRing surviving hot-swaps, POST/DELETE/GET /v1/cache/key, --kv-key-fd/--kv-require-key, and no_disk_cache/kv_key_id/kv_key_strict across Qwen4, NemoChonk, and Glimmer; verified via tools/qa.py --fast and 10/10 live daemon E2E contract checks.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
