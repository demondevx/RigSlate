<p>
  <a href="../README.md"><img src="assets/btn-back-readme.svg" alt="Back to README" height="32" /></a>&nbsp;
  <a href="HARDWARE_TUNING.md"><img src="assets/btn-hardware-tiers.svg" alt="Hardware Tiers" height="32" /></a>&nbsp;
  <a href="CUSTOM_LORAS.md"><img src="assets/btn-custom-loras.svg" alt="Custom LoRAs" height="32" /></a>&nbsp;
  <a href="TROUBLESHOOTING.md"><img src="assets/btn-troubleshooting.svg" alt="Troubleshooting" height="32" /></a>
</p>

# Third-Party Licenses and Open-Weight Notices

## RigSlate License Boundary

The RigSlate repository is licensed under the **MIT License** (see [LICENSE](../LICENSE)). This MIT grant covers all original source code and manifests authored in this repository:

- Studio web frontend (`apps/web`)
- Local FastAPI control plane, SQLite layer, hardware profiler, workflow compiler, Kokoro-82M CPU ONNX voiceover engine, PIL subtitle/title renderer, and model downloader (`apps/server`)
- 5 calibrated 17x17x17 `.cube` 3D Film LUTs (`assets/luts/`)
- 17 parameterized ComfyUI API workflow templates and pinned node manifest (`engine/workflows/`, `engine/nodes_manifest.json`)
- 73-entry open-weight model lockfile and 24 built-in camera preset definitions (`registry/models.json`, `registry/presets.json`)
- Platform installers, CLI utilities, Windows release bundle packager, Dockerfiles, tests, and documentation (`scripts/`, `docker/`, `tests/`, `docs/`)

Third-party model weights, camera LoRAs, and external runtime engines are **not** committed to or vendored in this repository. Each third-party model and runtime component remains subject to its respective upstream license.

## Open-Weight Model Families (`registry/models.json`)

Every entry in `registry/models.json` is verified against the following policy before inclusion:

- **Ungated access (`requires_auth: false`):** All 73 catalog entries are publicly downloadable from Hugging Face without user accounts, API tokens, or gated access requests.
- **Safe tensor serialization:** Only `.safetensors`, `.gguf`, and `.onnx` files are included. Pickle-based checkpoint formats (`.ckpt`, `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`) are excluded.
- **Pinned integrity:** Every entry records an exact byte size, source repository URL, upstream license identifier, and SHA-256 digest displayed in the Model Manager before download.

### Model Family Summary

| Model Family | Role in RigSlate | Count in Registry | Upstream License | Auth Required (`requires_auth`) |
| :--- | :--- | :--- | :--- | :--- |
| Wan 2.2 / Wan 2.1 (DiT and 3D VAE) | Primary I2V diffusion backbones (5B/14B GGUF & FP8) and 3D VAEs | 8 | `Apache-2.0` | `false` |
| UMT5-XXL | Multilingual text encoder (GGUF Q4_K_M and FP8 E4M3FN) | 2 | `Apache-2.0` | `false` |
| CLIP Vision H | Reference frame visual encoder for I2V and identity conditioning | 1 | `Apache-2.0` | `false` |
| LightX2V | Step-distillation LoRAs (4-step High/Low-Noise Lightning and compact Rank 32) | 3 | `Apache-2.0` | `false` |
| Camera Motion LoRAs | 24 Wan I2V directional presets + 1 LTX-2.3 Camera Controls LoRA | 25 | `Apache-2.0` (21) / `MIT` (3) / `OpenRAIL++` (1) | `false` |
| LTX-2.3 | Rapid distilled joint audio-video backbone (FP8 / GGUF Q4_K_M, Video/Audio VAEs, Connectors, 2x Spatial Latent Upscaler) | 6 | `LTX-Community-License` | `false` |
| SeedVR2 | Temporal-stable 1080p and 2K video upscaler (3B FP8, 7B Sharp FP8, EMA Video VAE FP16) | 3 | `Apache-2.0` | `false` |
| Gemma 3 12B IT | Multilingual text encoder for LTX-2.3 joint audio-video conditioning (FP8) | 1 | `Gemma-Terms-of-Use` | `false` |
| MMAudio 44k v2 | Universal video-to-audio Foley/SFX synthesizer (DiT, Audio VAE, Synchformer, DFN5B CLIP) | 4 | `MIT` | `false` |
| FLUX.1-schnell | Local start-frame text-to-image generator (FP8) | 1 | `Apache-2.0` | `false` |
| SDXL Turbo | Low-VRAM start-frame text-to-image generator (FP16) | 1 | `OpenRAIL++` | `false` |
| RealVisXL V5.0 | Photorealistic local start-frame text-to-image generator (FP16) | 1 | `CreativeML-OpenRAIL++-M` | `false` |
| PuLID | FaceID subject identity adapter for start-frame generation | 1 | `Apache-2.0` | `false` |
| Uni3C | 6-DoF 3D camera trajectory ControlNet (`PCDController`) | 1 | `Apache-2.0` | `false` |
| ReCamMaster | Video-to-video perspective re-camera backbone (Wan 2.1) | 1 | `MIT` | `false` |
| Real-ESRGAN | Optional 4x spatial upscaler (`RealESRGAN_x4plus`) | 1 | `BSD-3-Clause` | `false` |
| Practical-RIFE v4.26 | Optional frame interpolation network (24/48/60 fps) | 1 | `MIT` | `false` |
| Kokoro-82M v1.0 (ONNX & Voice Packs) | Local CPU/ONNX voiceover TTS (FP32 ONNX, Compact Q8F16 ONNX, and 6 SafeTensors voices) | 8 | `Apache-2.0` | `false` |
| ACE-Step 1.5 Turbo AIO | Original instrumental cinema music score synthesizer | 1 | `Apache-2.0` | `false` |
| Wav2Vec2 Large English | Audio feature encoder for Wan 2.2 S2V talking lip-sync (FP16) | 1 | `Apache-2.0` | `false` |
| Wan 2.2 S2V 14B | Audio-driven talking lip-sync diffusion backbone (FP8 Scaled and GGUF Q4_K_M) | 2 | `Apache-2.0` | `false` |

> Note on community-licensed weights: Models distributed under `LTX-Community-License` (`ltx23_distilled_fp8`, `ltx23_distilled_gguf_q4_k_m`, `ltx23_distilled_video_vae`, `ltx23_distilled_audio_vae`, `ltx23_distilled_embeddings_connectors`, `ltx23_spatial_upscaler_x2`), `Gemma-Terms-of-Use` (`gemma_3_12b_it_fp8_scaled`), `OpenRAIL++` (`sdxl_turbo_fp16`, `ltx23_camera_controls_lora`), and `CreativeML-OpenRAIL++-M` (`realvisxl_v5_fp16`) carry additional use or commercial terms defined by their upstream publishers. Review the license file in the corresponding Hugging Face repository before deploying those optional models in commercial workflows.

### Complete Registry Entry Matrix (`registry/models.json`)

All 73 entries listed below have `requires_auth: false`.

| `model_id` | Kind | Display Name | Upstream Repository (`repo_id`) | License | `requires_auth` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `wan22_ti2v_5b_gguf_q4_k_m` | `dit` | Wan 2.2 TI2V 5B (GGUF Q4_K_M) | `QuantStack/Wan2.2-TI2V-5B-GGUF` | `Apache-2.0` | `false` |
| `wan22_i2v_14b_gguf_q5_k_m` | `dit` | Wan 2.2 I2V 14B High-Noise (GGUF Q5_K_M) | `QuantStack/Wan2.2-I2V-A14B-GGUF` | `Apache-2.0` | `false` |
| `wan22_i2v_14b_low_noise_gguf_q5_k_m` | `dit` | Wan 2.2 I2V 14B Low-Noise (GGUF Q5_K_M) | `QuantStack/Wan2.2-I2V-A14B-GGUF` | `Apache-2.0` | `false` |
| `wan22_i2v_14b_fp8_e4m3fn` | `dit` | Wan 2.2 I2V 14B High-Noise (FP8 E4M3FN) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan22_i2v_14b_low_noise_fp8` | `dit` | Wan 2.2 I2V 14B Low-Noise (FP8 E4M3FN) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan21_i2v_14b_720p_fp8` | `dit` | Wan 2.1 I2V 14B 720p (FP8 E4M3FN) | `Comfy-Org/Wan_2.1_ComfyUI_repackaged` | `Apache-2.0` | `false` |
| `umt5_xxl_gguf_q4_k_m` | `text_encoder` | UMT5-XXL Text Encoder (GGUF Q4_K_M) | `city96/umt5-xxl-encoder-gguf` | `Apache-2.0` | `false` |
| `umt5_xxl_fp8_e4m3fn` | `text_encoder` | UMT5-XXL Text Encoder (FP8 E4M3FN) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan22_vae_fp16` | `vae` | Wan 2.2 3D VAE (FP16) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan21_vae_fp16` | `vae` | Wan 2.1 / 2.2 14B 3D VAE (FP16) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `clip_vision_h_fp16` | `clip_vision` | CLIP Vision H (FP16) | `Comfy-Org/Wan_2.1_ComfyUI_repackaged` | `Apache-2.0` | `false` |
| `wan_lightx2v_lightning_lora` | `distill_lora` | LightX2V 4-Step Lightning LoRA (Wan 2.2 I2V) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan_lightx2v_lightning_low_noise_lora` | `distill_lora` | LightX2V 4-Step Lightning LoRA Low-Noise (Wan 2.2 I2V) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan_lightx2v_rank32_lora` | `distill_lora` | LightX2V Compact Step-Distill LoRA (Rank 32) | `Kijai/WanVideo_comfy` | `Apache-2.0` | `false` |
| `ltx23_distilled_fp8` | `dit` | LTX-2.3 22B Distilled AV (FP8) | `Lightricks/LTX-2.3-fp8` | `LTX-Community-License` | `false` |
| `ltx23_distilled_gguf_q4_k_m` | `dit` | LTX-2.3 22B Distilled AV (GGUF Q4_K_M) | `unsloth/LTX-2.3-GGUF` | `LTX-Community-License` | `false` |
| `ltx23_distilled_video_vae` | `vae` | LTX-2.3 Distilled Video VAE | `unsloth/LTX-2.3-GGUF` | `LTX-Community-License` | `false` |
| `ltx23_distilled_audio_vae` | `audio_gen` | LTX-2.3 Distilled Audio VAE | `unsloth/LTX-2.3-GGUF` | `LTX-Community-License` | `false` |
| `ltx23_distilled_embeddings_connectors` | `text_encoder` | LTX-2.3 Distilled Text Connectors | `unsloth/LTX-2.3-GGUF` | `LTX-Community-License` | `false` |
| `ltx23_spatial_upscaler_x2` | `upscaler` | LTX-2.3 2x Spatial Latent Upscaler (v1.1) | `Lightricks/LTX-2.3` | `LTX-Community-License` | `false` |
| `gemma_3_12b_it_fp8_scaled` | `text_encoder` | Gemma 3 12B IT Text Encoder (FP8) | `Comfy-Org/ltx-2` | `Gemma-Terms-of-Use` | `false` |
| `mmaudio_large_44k_v2_fp16` | `audio_gen` | MMAudio Large 44k v2 Foley Synthesizer (FP16) | `Kijai/MMAudio_safetensors` | `MIT` | `false` |
| `mmaudio_vae_44k_fp16` | `audio_gen` | MMAudio 44k Audio VAE (FP16) | `Kijai/MMAudio_safetensors` | `MIT` | `false` |
| `mmaudio_synchformer_fp16` | `audio_gen` | MMAudio Synchformer Visual Aligner (FP16) | `Kijai/MMAudio_safetensors` | `MIT` | `false` |
| `mmaudio_clip_vit_h_fp16` | `audio_gen` | MMAudio DFN5B CLIP ViT-H-14 (FP16) | `Kijai/MMAudio_safetensors` | `MIT` | `false` |
| `flux1_schnell_fp8` | `image_gen` | FLUX.1-schnell Start-Frame Generator (FP8) | `Comfy-Org/flux1-schnell` | `Apache-2.0` | `false` |
| `sdxl_turbo_fp16` | `image_gen` | SDXL Turbo 1.0 Start-Frame Generator (FP16) | `stabilityai/sdxl-turbo` | `OpenRAIL++` | `false` |
| `realvisxl_v5_fp16` | `image_gen` | RealVisXL V5.0 Photorealistic Start-Frame Generator (FP16) | `SG161222/RealVisXL_V5.0` | `CreativeML-OpenRAIL++-M` | `false` |
| `pulid_flux_v091` | `image_gen` | PuLID FaceID Identity Adapter (v0.9.1) | `guozinan/PuLID` | `Apache-2.0` | `false` |
| `uni3c_pcd_controller` | `dit` | Uni3C PCDController 3D Camera ControlNet (FP16) | `Kijai/WanVideo_comfy` | `Apache-2.0` | `false` |
| `recammaster_wan21` | `dit` | ReCamMaster Wan 2.1 Video Re-Camera (BF16) | `Kijai/WanVideo_comfy` | `MIT` | `false` |
| `realesrgan_x4plus` | `upscaler` | Real-ESRGAN 4x Spatial Upscaler | `polypo/RealESRGAN_x4_safetensors` | `BSD-3-Clause` | `false` |
| `rife_v4` | `interpolator` | Practical-RIFE v4.26 Frame Interpolator | `Comfy-Org/frame_interpolation` | `MIT` | `false` |
| `wan_cam_dolly_in_v1` | `camera_lora` | Camera LoRA: Dolly Push-In | `lovis93/Motion-Lora-Camera-Push-In-Wan-14B-720p-I2V` | `Apache-2.0` | `false` |
| `wan_cam_dolly_out_v1` | `camera_lora` | Camera LoRA: Dolly Pull-Out | `Muapi/crash-zoom-out-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_crash_zoom_in_v1` | `camera_lora` | Camera LoRA: Crash Zoom In | `Muapi/crash-zoom-in-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_vertigo_zoom_v1` | `camera_lora` | Camera LoRA: Dolly Zoom (Vertigo) | `ostris/wan21_i2v_dolly_zoom_lora` | `MIT` | `false` |
| `wan_cam_truck_left_v1` | `camera_lora` | Camera LoRA: Lateral Track Left | `Kijai/WanVideo_comfy` | `Apache-2.0` | `false` |
| `wan_cam_truck_right_v1` | `camera_lora` | Camera LoRA: Lateral Track Right | `Kijai/WanVideo_comfy` | `Apache-2.0` | `false` |
| `wan_cam_pan_left_v1` | `camera_lora` | Camera LoRA: Tripod Pan Left | `mickmumpitz/Wan2.1-Pano360-LoRA` | `Apache-2.0` | `false` |
| `wan_cam_pan_right_v1` | `camera_lora` | Camera LoRA: Tripod Pan Right | `mickmumpitz/Wan2.1-Pano360-LoRA` | `Apache-2.0` | `false` |
| `wan_cam_orbit_cw_v1` | `camera_lora` | Camera LoRA: Half Orbit Clockwise | `ostris/wan22_i2v_14b_orbit_shot_lora` | `MIT` | `false` |
| `wan_cam_orbit_ccw_v1` | `camera_lora` | Camera LoRA: Half Orbit Counter-CW | `NikolaSigmoid/wan2.2-i2v-lora-camera-rotation` | `Apache-2.0` | `false` |
| `wan_cam_orbit_360_v1` | `camera_lora` | Camera LoRA: 360 Hero Orbit | `Muapi/360-orbit-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_low_arc_v1` | `camera_lora` | Camera LoRA: Low-Angle Arc | `Muapi/arc-shot-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_crane_up_v1` | `camera_lora` | Camera LoRA: Crane Up Reveal | `Muapi/crane-up-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_crane_down_v1` | `camera_lora` | Camera LoRA: Crane Down Descent | `Muapi/crane-down-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_fpv_dive_v1` | `camera_lora` | Camera LoRA: FPV Drone Dive | `Muapi/crane-down-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_overhead_pullback_v1` | `camera_lora` | Camera LoRA: Top-Down Pullback | `Muapi/crane-overhead-camera-motion-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_locked_tripod_v1` | `camera_lora` | Camera LoRA: Locked Tripod | `Kijai/WanVideo_comfy` | `Apache-2.0` | `false` |
| `wan_cam_handheld_doc_v1` | `camera_lora` | Camera LoRA: Documentary Handheld | `Kijai/WanVideo_comfy` | `Apache-2.0` | `false` |
| `wan_cam_snorricam_v1` | `camera_lora` | Camera LoRA: Snorricam Body Rig | `Muapi/the-walking-back-wan-i2v-14b` | `Apache-2.0` | `false` |
| `wan_cam_follow_behind_v1` | `camera_lora` | Camera LoRA: Over-Shoulder Follow | `Isi99999/Wan2.1_14B-480p_I2V_LoRAs` | `Apache-2.0` | `false` |
| `wan_cam_whip_pan_right_v1` | `camera_lora` | Camera LoRA: Whip Pan Right | `mickmumpitz/Wan2.1-Pano360-LoRA` | `Apache-2.0` | `false` |
| `wan_cam_dutch_roll_v1` | `camera_lora` | Camera LoRA: Dutch Roll Tilt | `Muapi/camerarotation-wan2.1-i2v-720p` | `Apache-2.0` | `false` |
| `wan_cam_bullet_time_v1` | `camera_lora` | Camera LoRA: Bullet-Time Orbit | `Muapi/matrix-bullet-time-camera-effect-wan2.1-i2v-lora` | `Apache-2.0` | `false` |
| `wan_cam_rack_focus_v1` | `camera_lora` | Camera LoRA: Slow Push + Rack Focus | `AhsanHareem/wan-dolly-in-lora` | `MIT` | `false` |
| `seedvr2_3b_fp8` | `upscaler` | SeedVR2 3B Video Upscaler (FP8 E4M3FN) | `Comfy-Org/SeedVR2` | `Apache-2.0` | `false` |
| `seedvr2_7b_sharp_fp8` | `upscaler` | SeedVR2 7B Sharp Video Upscaler (FP8 E4M3FN) | `Comfy-Org/SeedVR2` | `Apache-2.0` | `false` |
| `seedvr2_ema_vae_fp16` | `vae` | SeedVR2 EMA Video VAE (FP16) | `Comfy-Org/SeedVR2` | `Apache-2.0` | `false` |
| `ltx23_camera_controls_lora` | `camera_lora` | LTX-2.3 Camera Controls LoRA | `Muapi/camera-controls-ltx-2.3` | `OpenRAIL++` | `false` |
| `kokoro_82m_v1_onnx` | `audio_gen` | Kokoro-82M v1.0 Local Voiceover TTS (FP32 ONNX) | `onnx-community/Kokoro-82M-v1.0-ONNX` | `Apache-2.0` | `false` |
| `kokoro_82m_v1_q8f16_onnx` | `audio_gen` | Kokoro-82M v1.0 Local Voiceover TTS (Compact Q8F16 ONNX) | `onnx-community/Kokoro-82M-v1.0-ONNX` | `Apache-2.0` | `false` |
| `kokoro_voice_af_heart` | `audio_gen` | Kokoro Voice: Heart (US Warm Female) | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | `false` |
| `kokoro_voice_af_bella` | `audio_gen` | Kokoro Voice: Bella (US Expressive Female) | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | `false` |
| `kokoro_voice_am_adam` | `audio_gen` | Kokoro Voice: Adam (US Deep Cinema Male) | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | `false` |
| `kokoro_voice_am_michael` | `audio_gen` | Kokoro Voice: Michael (US Documentary Male) | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | `false` |
| `kokoro_voice_bf_emma` | `audio_gen` | Kokoro Voice: Emma (UK Classic Female) | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | `false` |
| `kokoro_voice_bm_george` | `audio_gen` | Kokoro Voice: George (UK Authoritative Narrator) | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | `false` |
| `acestep_15_turbo_aio` | `audio_gen` | ACE-Step 1.5 Turbo AIO Cinema Music Score | `Comfy-Org/ace_step_1.5_ComfyUI_files` | `Apache-2.0` | `false` |
| `wav2vec2_large_english_fp16` | `audio_gen` | Wav2Vec2 Large English Audio Encoder (FP16) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan22_s2v_14b_fp8` | `dit` | Wan 2.2 S2V 14B Talking Lip-Sync (FP8 Scaled) | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | `Apache-2.0` | `false` |
| `wan22_s2v_14b_q4_k_m` | `dit` | Wan 2.2 S2V 14B Talking Lip-Sync (GGUF Q4_K_M) | `QuantStack/Wan2.2-S2V-14B-GGUF` | `Apache-2.0` | `false` |

## Out-of-Process Runtime Dependencies

RigSlate avoids linking or vendoring copyleft runtime engines into the MIT codebase. External tools run as separate OS processes or containers and communicate strictly across documented network or CLI boundaries.

### ComfyUI (`GPL-3.0`)

- **Upstream repository:** `https://github.com/comfyanonymous/ComfyUI.git` (pinned commit SHA tracked in `engine/nodes_manifest.json`)
- **License:** GNU General Public License v3.0 (`GPL-3.0`)
- **Isolation boundary:** ComfyUI is never vendored, copied, or imported as a Python module inside RigSlate. Platform installers (`scripts/install.sh`, `scripts/install.bat`) clone ComfyUI into a separate external directory (`~/.rigslate/engine/ComfyUI`) with its own Python virtual environment, and Docker deployments run ComfyUI in an isolated container. RigSlate communicates with ComfyUI exclusively over loopback HTTP and WebSocket APIs (`http://127.0.0.1:8188` by default) and shares model directories through a generated `extra_model_paths.yaml` file passed via `--extra-model-paths-config`.

### Pinned External ComfyUI Custom Nodes

The following 5 custom node packages are installed externally inside `~/.rigslate/engine/ComfyUI/custom_nodes/` (or the engine Docker image) at the commit SHAs pinned in `engine/nodes_manifest.json`. None of their source files are vendored in RigSlate. All 17 RigSlate v0.3.0 workflows (including ACE-Step 1.5, Practical-RIFE v4.26, Wan 2.2 FLF2V, and Wan 2.2 S2V) run on ComfyUI core nodes plus these 5 pinned packs with zero additional custom nodes required.

| Custom Node Package | Upstream Repository | License | Required Tiers |
| :--- | :--- | :--- | :--- |
| `ComfyUI-GGUF` | `https://github.com/city96/ComfyUI-GGUF.git` | `Apache-2.0` | `tier_low_8g`, `tier_mid_12g` |
| `ComfyUI-KJNodes` | `https://github.com/kijai/ComfyUI-KJNodes.git` | `GPL-3.0` | All tiers |
| `ComfyUI-WanVideoWrapper` | `https://github.com/kijai/ComfyUI-WanVideoWrapper.git` | `Apache-2.0` | All tiers |
| `ComfyUI-VideoHelperSuite` | `https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git` | `GPL-3.0` | All tiers |
| `ComfyUI-MMAudio` | `https://github.com/kijai/ComfyUI-MMAudio.git` | `MIT` | All tiers |

### FFmpeg and FFprobe (`LGPL-2.1` / `GPL-2.0`)

- **Upstream project:** `https://ffmpeg.org/`
- **License:** `LGPL-2.1` (base builds) or `GPL-2.0` / `GPL-3.0` (system packages compiled with `--enable-gpl`, such as builds bundling `libx264` or `libx265`)
- **Isolation boundary:** RigSlate does not vendor, statically link, or dynamically bind FFmpeg C libraries. Instead, `apps/server/rigslate_server/media/ffmpeg.py` resolves `ffmpeg` and `ffprobe` from the host `PATH` and invokes them strictly as external CLI subprocesses (`asyncio.create_subprocess_exec` with argument arrays and no shell execution) for media probing, aspect-ratio cropping, H.264 MP4 muxing (`+faststart`), poster thumbnails, and timeline concatenation.

## Application Library Dependency Hygiene

Direct Python dependencies declared in `apps/server/pyproject.toml` (FastAPI, Uvicorn, Pydantic, Pydantic Settings, SQLAlchemy, Alembic, aiosqlite, httpx, NumPy, `onnxruntime`, Pillow, psutil, python-multipart, PyYAML, and websockets) and frontend dependencies declared in `apps/web/package.json` (React, Vite, Tailwind CSS, TanStack Query, Zustand, Three.js, and Lucide) use permissive open-source licenses (`MIT`, `BSD`, `Apache-2.0`, `ISC`, or `HPND`).

Zero GPL-licensed Python or JavaScript libraries are imported or bundled in MIT-licensed `apps/server` or `apps/web`:

- **Zero GPL `espeak-ng` dependency:** Local Kokoro-82M voiceover phonemization runs directly in Python using bundled `Apache-2.0` English US/UK IPA lexicons derived from `hexgrad/misaki` (`apps/server/rigslate_server/audio/data/`) plus `MIT`-licensed `onnxruntime`.
- **Zero `libfreetype` dependency for titles and subtitles:** Opening title cards, end credits, and burned-in cinema subtitles are rendered with Pillow (`PIL`) PNG overlays composited by out-of-process FFmpeg, avoiding FFmpeg `drawtext`/`libfreetype` build dependencies.
- **Bundled 3D Film LUTs (`assets/luts/`):** All five 17x17x17 `.cube` LUT files (`kodak_2383.cube`, `teal_orange.cube`, `dark_fantasy_cold.cube`, `anime_vivid.cube`, `cinema_noir.cube`) are original RigSlate assets released under the `MIT` License.

### Local Voiceover TTS Runtime and v0.3.0 Component Notices

| Component | Upstream Repository / Project | License | Role in RigSlate |
| :--- | :--- | :--- | :--- |
| `onnxruntime` | `https://github.com/microsoft/onnxruntime` | `MIT` | Local CPU/ONNX inference runtime for Kokoro-82M v1.0 voiceover synthesis |
| `hexgrad/misaki` IPA lexicons | `https://github.com/hexgrad/misaki` | `Apache-2.0` | Bundled US/UK English grapheme-to-phoneme IPA lexicons for Kokoro-82M (zero GPL `espeak-ng`) |
| Kokoro-82M v1.0 ONNX | `onnx-community/Kokoro-82M-v1.0-ONNX` | `Apache-2.0` | Ungated FP32 and compact Q8F16 ONNX acoustic voiceover checkpoints |
| Kokoro-82M Voice Packs | `rsxdalv/Kokoro-82M-safetensors` | `Apache-2.0` | Six pure SafeTensors speaker voice embeddings (`af_heart`, `af_bella`, `am_adam`, `am_michael`, `bf_emma`, `bm_george`) |
| Practical-RIFE v4.26 | `Comfy-Org/frame_interpolation` | `MIT` | ComfyUI native optical-flow frame interpolation checkpoint (`rife_v4.26.safetensors`, `24`/`48`/`60 fps`) |
| ACE-Step 1.5 Turbo AIO | `Comfy-Org/ace_step_1.5_ComfyUI_files` | `Apache-2.0` | ComfyUI native instrumental cinema film score checkpoint (`ace_step_1.5_turbo_aio.safetensors`) |
| Wan 2.2 S2V 14B & Wav2Vec2 | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`, `QuantStack/Wan2.2-S2V-14B-GGUF` | `Apache-2.0` | Audio-driven talking lip-sync diffusion backbones (`FP8`, `GGUF Q4_K_M`) and `wav2vec2_large_english_fp16` audio encoder |
