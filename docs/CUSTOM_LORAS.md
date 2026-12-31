<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="HARDWARE_TUNING.md"><img src="assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="LOCAL_DEVELOPMENT.md"><img src="assets/btn-local-dev.svg" alt="Local Dev Guide" height="32" /></a>&nbsp;
  <a href="TROUBLESHOOTING.md"><img src="assets/btn-troubleshooting.svg" alt="Troubleshooting" height="32" /></a>
</p>

# Custom Camera LoRAs and Community Presets

RigSlate ships with 24 built-in camera presets defined in `registry/presets.json`. You can extend the catalog with custom camera motion LoRAs or community `.rigpreset.json` manifests without modifying application source code.

Custom presets are validated on import, stored as standalone JSON files under `~/.rigslate/custom_presets/` (or `<RIGSLATE_HOME_DIR>/custom_presets/`), and re-validated automatically every time the local control plane starts.

## Preset File Format (`.rigpreset.json`)

A `.rigpreset.json` manifest pairs a `.safetensors` LoRA file with strength bounds, prompt directives, compatible engine backends, and default camera settings.

### Example: Remote Hugging Face Preset

```json
{
  "schema_version": "1.0",
  "id": "custom_steadicam_corridor",
  "name": "Steadicam Corridor Follow",
  "author": "cinema_ops",
  "license": "MIT",
  "category": "handheld_rig",
  "description": "Forward steadicam tracking move down a narrow hallway with level horizon.",
  "engine_compat": ["wan22_i2v"],
  "control_mode": "camera_lora",
  "lora": {
    "filename": "steadicam_corridor_wan22.safetensors",
    "download_url": "https://huggingface.co/example-org/steadicam-corridor-wan22/resolve/main/steadicam_corridor_wan22.safetensors",
    "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "trigger_phrase": "steadicam forward tracking",
    "default_strength": 0.9,
    "min_strength": 0.4,
    "max_strength": 1.25
  },
  "prompt_directives": {
    "prefix": "steadicam tracking shot moving forward down a narrow corridor",
    "suffix": "smooth horizon, cinematic depth of field"
  },
  "defaults": {
    "speed_curve": "linear",
    "lens_mm": 35,
    "duration_sec": 5
  }
}
```

### Example: Local Disk LoRA Preset

When the `.safetensors` file is already placed in `~/.rigslate/models/loras/` (or `<RIGSLATE_MODELS_DIR>/loras/`), omit `download_url` (or set it to `null`). You may also omit `sha256`; RigSlate hashes the local file during import and pins the computed digest into the saved preset manifest.

```json
{
  "schema_version": "1.0",
  "id": "local_jib_sweep_left",
  "name": "Local Jib Sweep Left",
  "author": "studio_local",
  "license": "Apache-2.0",
  "category": "crane_aerial",
  "description": "Elevated sweeping jib arc from right to left across foreground elements.",
  "engine_compat": ["wan22_i2v", "wan21_i2v"],
  "control_mode": "camera_lora",
  "lora": {
    "filename": "jib_sweep_left_wan22.safetensors",
    "download_url": null,
    "sha256": null,
    "default_strength": 0.85,
    "min_strength": 0.35,
    "max_strength": 1.3
  },
  "prompt_directives": {
    "prefix": "elevated crane jib sweeping smoothly to the left over the scene",
    "suffix": "consistent parallax, steady horizon, natural motion blur"
  },
  "defaults": {
    "speed_curve": "ease_in_out",
    "lens_mm": 24,
    "duration_sec": 5
  }
}
```

### Schema Field Reference

| Field | Type | Required | Default / Allowed Values | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `schema_version` | string | No | `"1.0"` | Non-blank string, max 16 characters. |
| `id` | string | Yes | `^[a-z0-9_]{3,48}$` | Must be unique across built-in and custom presets. |
| `name` | string | Yes | 1 to 100 chars | Non-blank display label shown on the preset card. |
| `author` | string or `null` | No | `null` | Optional creator handle, max 80 characters. |
| `license` | string | No | `"MIT"` | Non-blank license identifier, max 64 characters. |
| `category` | string | Yes | `push_pull`, `dolly_track`, `orbit_arc`, `crane_aerial`, `handheld_rig`, `stylized_lens` | Determines the category tab in the Camera Presets panel. |
| `description` | string | No | `""` | Short summary shown on the preset card, max 400 characters. |
| `engine_compat` | string[] | No | `["wan22_i2v"]` | Non-empty array from `wan22_i2v`, `wan21_i2v`, `ltx_i2v`, `uni3c_3dcam`, `recammaster_v2v`. |
| `control_mode` | string | No | `"camera_lora"` | One of `camera_lora`, `uni3c`, `recammaster`. |
| `lora.filename` | string | Yes | Plain `.safetensors` filename | Max 200 characters. No path separators, colons, whitespace, or traversal. |
| `lora.download_url` | string or `null` | Conditional | `null` | Required for remote presets; omit or set `null` for local-disk imports. |
| `lora.sha256` | string or `null` | Conditional | `null` | 64-character hex digest. Mandatory when `download_url` is set; auto-pinned on local import if omitted. |
| `lora.trigger_phrase` | string | No | `""` | Optional trained LoRA trigger token (up to 200 chars), injected cleanly once into the compiled positive prompt without duplicating existing words. |
| `lora.default_strength` | number | No | `0.85` | Finite float in `[0.0, 2.0]`. |
| `lora.min_strength` | number | No | `0.3` | Finite float in `[0.0, 2.0]`, must be `<= default_strength`. |
| `lora.max_strength` | number | No | `1.3` | Finite float in `[0.0, 2.0]`, must be `>= default_strength`. |
| `prompt_directives.prefix` | string | Yes | - | Camera motion cues prepended to the compiled prompt. |
| `prompt_directives.suffix` | string | Yes | - | Framing and stability cues appended to the compiled prompt. |
| `defaults.speed_curve` | string | No | `"ease_in_out"` | One of `linear`, `ease_in`, `ease_out`, `ease_in_out`. |
| `defaults.lens_mm` | integer | No | `35` | One of `24`, `35`, `50`, `85`. |
| `defaults.duration_sec` | integer | No | `5` | One of `3`, `5`. |
| `trajectory_template` | object | No | `{}` | Optional JSON object carrying 3D preview or trajectory keyframes. |

## Security and Schema Enforcement Checklist

Every custom preset is checked against these rules on import (`POST /api/v1/presets/import`) and again on every server startup when loading `~/.rigslate/custom_presets/`:

- **Preset ID format (`^[a-z0-9_]{3,48}$`):** Only ASCII lowercase letters, digits, and underscores between 3 and 48 characters are accepted. Uppercase letters, hyphens, spaces, and punctuation are rejected.
- **No built-in or duplicate ID collisions:** Importing an ID that matches any of the 24 built-in presets or an already imported custom preset returns HTTP `409` (`CONFLICT`). Reserved built-in IDs are:
  - `dolly_push_in`, `dolly_pull_out`, `crash_zoom_in`, `vertigo_dolly_zoom`
  - `truck_left`, `truck_right`, `pan_left`, `pan_right`
  - `orbit_cw_180`, `orbit_ccw_180`, `orbit_360_hero`, `low_arc_reveal`
  - `crane_up_reveal`, `crane_down_land`, `fpv_dive`, `overhead_godseye`
  - `locked_tripod`, `handheld_doc`, `snorricam_chest`, `follow_behind`
  - `whip_pan_right`, `dutch_tilt_roll`, `bullet_time_freeze`, `rack_focus_push`
- **SafeTensors weights only:** `lora.filename` must end with `.safetensors`. Pickle-based checkpoint formats (`.ckpt`, `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`) are rejected with HTTP `422` (`UNSAFE_WEIGHT_FORMAT`) to prevent arbitrary code execution on deserialization.
- **No path separators or traversal:** `lora.filename` cannot contain `/`, `\`, `..`, `:`, NUL bytes, whitespace, control characters, or leading/trailing dots.
- **HTTPS Hugging Face allowlist for remote imports:**
  - `download_url` must use `https://` on standard port `443`, without embedded credentials (`user:pass@`) or IP literal hosts.
  - The Studio UI validates `https://huggingface.co/...`. The backend URL validator permits `huggingface.co`, `hf.co`, `cdn-lfs.huggingface.co`, `cdn-lfs-us-1.huggingface.co`, and `cdn-lfs-eu-1.huggingface.co`.
  - Remote presets must include a valid 64-character hexadecimal `sha256` checksum (normalized to lowercase). Missing or malformed digests are rejected with HTTP `400` (`INVALID_PRESET`).
- **Automatic local SHA-256 pinning:**
  - When `download_url` is omitted or `null`, RigSlate checks that `<RIGSLATE_MODELS_DIR>/loras/<filename>` (default `~/.rigslate/models/loras/<filename>`) exists and resolves strictly inside the `loras/` root.
  - If the file is absent, the API returns HTTP `404` (`NOT_FOUND`).
  - If `sha256` is omitted, RigSlate computes the SHA-256 digest of the local `.safetensors` file and writes that pinned hash into `~/.rigslate/custom_presets/<id>.rigpreset.json`.
  - If `sha256` is provided for a local file, RigSlate computes the file's actual hash and rejects any mismatch with HTTP `422` (`CHECKSUM_MISMATCH`).
- **LoRA strength bounds:** `min_strength`, `default_strength`, and `max_strength` must all fall within `[0.0, 2.0]` and satisfy `min_strength <= default_strength <= max_strength`.
- **Startup re-validation and containment:** On boot, RigSlate verifies that each `*.rigpreset.json` file stays within `~/.rigslate/custom_presets/` and re-checks every rule above. Any file that fails validation is logged and skipped without blocking startup.
- **Loopback same-origin protection:** `POST /api/v1/presets/import` and `DELETE /api/v1/presets/{preset_id}` reject cross-origin browser requests from non-loopback origins with HTTP `403` (`ORIGIN_FORBIDDEN`).

## Computing a LoRA SHA-256 Checksum

To generate the 64-character lowercase hexadecimal digest for a `.safetensors` file before authoring a `.rigpreset.json` manifest:

Linux:

```bash
sha256sum ~/.rigslate/models/loras/steadicam_corridor_wan22.safetensors
```

macOS:

```bash
shasum -a 256 ~/.rigslate/models/loras/steadicam_corridor_wan22.safetensors
```

Windows (PowerShell):

```powershell
(Get-FileHash -Algorithm SHA256 "$HOME\.rigslate\models\loras\steadicam_corridor_wan22.safetensors").Hash.ToLowerInvariant()
```

## Importing via the Studio UI

1. If using a local LoRA weight, copy your `.safetensors` file into `~/.rigslate/models/loras/` (or the `loras/` folder inside your configured Models Directory from Settings).
2. In the left Studio pane under **Camera Presets**, click **Import** to open the **Import Custom Camera Preset** modal.
3. Choose either authoring method:
   - Click **Load .rigpreset.json File** to parse a manifest from disk and prefill all form fields automatically.
   - Or enter the metadata, LoRA source, strength bounds, prompt directives, and camera defaults directly in the form.
4. Select the LoRA source mode:
   - **Remote Hugging Face URL:** Enter the plain `.safetensors` filename, the `https://huggingface.co/...` download URL, and the 64-character hex SHA-256 checksum.
   - **Local LoRA in models/loras/:** Enter the exact `.safetensors` filename placed in `models/loras/`. RigSlate calculates and pins the SHA-256 hash automatically when you submit.
5. Verify that every item in the live validation checklist passes, then click **Import Custom Preset**.

Once imported, the preset appears immediately in the **Camera Presets** grid with a **Custom** badge. Its readiness dot indicates whether the local `.safetensors` file and base video model are cached (`ready` vs `missing_lora` / `missing_base_model`).

## Importing via the REST API

You can import presets directly against the local control plane (`http://127.0.0.1:8420` by default) using `POST /api/v1/presets/import`.

### Remote Preset Example (`curl`)

```bash
curl -sS -X POST http://127.0.0.1:8420/api/v1/presets/import \
  -H "Content-Type: application/json" \
  -d @custom_steadicam_corridor.rigpreset.json
```

### Local LoRA Preset Example (`curl`)

Place `jib_sweep_left_wan22.safetensors` inside `~/.rigslate/models/loras/`, then submit the manifest:

```bash
curl -sS -X POST http://127.0.0.1:8420/api/v1/presets/import \
  -H "Content-Type: application/json" \
  -d '{
    "schema_version": "1.0",
    "id": "local_jib_sweep_left",
    "name": "Local Jib Sweep Left",
    "author": "studio_local",
    "license": "Apache-2.0",
    "category": "crane_aerial",
    "engine_compat": ["wan22_i2v"],
    "control_mode": "camera_lora",
    "lora": {
      "filename": "jib_sweep_left_wan22.safetensors",
      "default_strength": 0.85,
      "min_strength": 0.35,
      "max_strength": 1.3
    },
    "prompt_directives": {
      "prefix": "elevated crane jib sweeping smoothly to the left over the scene",
      "suffix": "consistent parallax, steady horizon, natural motion blur"
    },
    "defaults": {
      "speed_curve": "ease_in_out",
      "lens_mm": 24,
      "duration_sec": 5
    }
  }'
```

A successful import returns HTTP `201 Created` with the normalized `CameraPresetOut` payload, including `is_custom: true`, the pinned lowercase `lora.sha256`, and the computed `readiness` status.

### Common Import Error Responses

| HTTP Status | `error_code` | Cause |
| :--- | :--- | :--- |
| `400` | `INVALID_PRESET` | Invalid `id` regex, blank required string, non-`.safetensors` extension, or missing/malformed 64-hex `sha256` on a remote import. |
| `400` | `INVALID_PATH` | Path separators, traversal (`..`), colon (`:`), non-HTTPS `download_url`, disallowed download host, or IP literal host. |
| `400` | `VALIDATION_ERROR` | Strength bounds violate `min_strength <= default_strength <= max_strength`. |
| `404` | `NOT_FOUND` | Local LoRA file does not exist inside `<RIGSLATE_MODELS_DIR>/loras/`. |
| `409` | `CONFLICT` | Preset `id` collides with a built-in preset or an already imported custom preset. |
| `422` | `UNSAFE_WEIGHT_FORMAT` | Pickle-based weight extension (`.ckpt`, `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`). |
| `422` | `CHECKSUM_MISMATCH` | Local LoRA file's computed SHA-256 does not match the `sha256` supplied in the request. |

## Managing and Deleting Custom Presets

### Storage Layout

Validated custom presets are persisted atomically as individual JSON files:

```text
~/.rigslate/
  custom_presets/
    custom_steadicam_corridor.rigpreset.json
    local_jib_sweep_left.rigpreset.json
  models/
    loras/
      jib_sweep_left_wan22.safetensors
```

### Listing and Inspecting Custom Presets

- `GET /api/v1/presets` returns both built-in and custom presets. Custom presets carry `"is_custom": true`.
- `GET /api/v1/presets/{preset_id}` returns a single preset with live `readiness` state.

### Deleting a Custom Preset

- **Studio UI:** Locate the preset card marked with the **Custom** badge in the **Camera Presets** panel and click its delete (trash) button.
- **REST API:**

```bash
curl -sS -i -X DELETE http://127.0.0.1:8420/api/v1/presets/local_jib_sweep_left
```

Deleting a custom preset returns HTTP `204 No Content`, removes `~/.rigslate/custom_presets/<preset_id>.rigpreset.json`, and evicts it from the active preset cache. Built-in presets cannot be deleted and return HTTP `400` (`VALIDATION_ERROR`).

Deleting a preset removes only its `.rigpreset.json` manifest. The underlying `.safetensors` file in `~/.rigslate/models/loras/` is preserved on disk so shared LoRA weights or previously recorded takes remain intact.

### Updating an Existing Custom Preset

Because preset IDs must remain unique, update an imported preset by either:

1. Deleting the preset via the Studio UI or `DELETE /api/v1/presets/{preset_id}` and re-importing the revised `.rigpreset.json` manifest.
2. Editing `~/.rigslate/custom_presets/<preset_id>.rigpreset.json` directly on disk and restarting the RigSlate server so the updated manifest is re-validated and reloaded.
