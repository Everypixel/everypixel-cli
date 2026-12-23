# Changelog

## [0.11.0] - 2026-12-23

- Add PixVerse V7 video generation from text, an opening frame, or multimodal references.

## [0.10.1] - 2026-12-21

- Remove Gemini Omni 1.1 from video generation and editing commands.

## [0.10.0] - 2026-12-16

- Add FLUX 3.1 image and video generation and editing with Fast and High quality.
- Add Mirelo SFX 2.1 to `run video_soundtrack`. Soundtrack generation returns WAV audio.

## [0.9.0] - 2026-12-09

- Add Nano Banana 3 image generation and editing up to 8K.
- Add HappyWan video generation from text, frames, or multimodal references.
- Add MiniMax H3 Turbo image lip sync at 720p.

## [0.8.0] - 2026-12-02

- Add Kling 4 video generation and editing.
- Remove Kling 2.6 from video generation.

## [0.7.0] - 2026-11-25

- Replace Z-Image with Krea 2 as the default image generation model.
- Add Seedream 5.5 image generation and editing.
- Add 4:5 and 5:4 image size presets for supported models.
- Show the billed cost when a Grok task is blocked by moderation and the API reports a charge.

## [0.6.1] - 2026-11-18

- Add Gemini Omni 1.2 Flash video generation and editing.
- Add HeyGen Avatar 6 and Turbo photo animation with audio and 2K output.

## [0.6.0] - 2026-11-16

- Add GPT Image 2.6 Sunburst with format, compression, and animation controls.
- Add HeyGen Avatar 4, video lipsync, translation, and voice/language catalogs.

## [0.5.2] - 2026-11-04

- Add Seedance seeds and Seedance 2.5 draft previews with final rendering.

## [0.5.1] - 2026-10-28

- Add account balance lookup and request cost estimation with `--estimate-cost`.
- Support Seedance generation with first/last frames or reference images.

## [0.5.0] - 2026-10-12

- Add FLUX.3 images, Nano Banana 2.1, Nano Banana 2 Lite, and Seedream 5 Flash.
- Add Gemini Omni 1.1 video generation and editing, and video editing by source task ID.
- Support 1080p video with Grok Imagine 1.5.

## [0.4.1] - 2026-10-08

- Display estimated and billed generation costs, including chat responses.
- Report observed queue time while waiting for tasks.

## [0.4.0] - 2026-10-07

- Add ElevenLabs speech synthesis and voice design.
- Add saved voice creation, listing, deletion, and Qwen cloning by voice ID.

## [0.3.0] - 2026-09-18

- Add GPT Image 2.5 Sunburst and quality selection for GPT Image models.
- Add GLM-5.3 chat with streaming and tool-call support.

## [0.2.2] - 2026-09-11

- Increase the default task wait timeout to 30 minutes for long video generation.

## [0.2.1] - 2026-09-11

- Support up to 9 image, 3 video, and 3 audio references for MiniMax H3/Turbo.

## [0.2.0] - 2026-09-09

- Add MiniMax H3/Turbo, WAN 3.0, Flux 3, and Seedance 2.5 video models.
- Add Recraft vector generation, palette controls, and image-to-SVG conversion.
- Update Grok Imagine models, image-edit input limits, and megapixel controls.
- Add Topaz 4K video upscaling and 720p lipsync.

## [0.1.0] - 2026-08-17

Initial public release.

### Added

- Image generation with `zimage`, `wan22`, `wan2.7`, `wan2.7-pro`, `flux2`,
  `grok`, `grok_quality`, `gemini-3.1-flash`, `gemini-3-pro`,
  `seedream-5-pro`, `seedream-5`, and GPT Image 2 low, medium, and high models.
- Image editing with `flux2`, `qwen`, `wan2.7`, `wan2.7-pro`, `grok`,
  `grok_quality`, Gemini 3, Seedream 5, and GPT Image 2 model families.
- Image upscaling with `seedvr2`, camera-angle generation, and color transfer.
- Video generation with `wan22`, `ltx23`, `grok`, `grok15`, `veo-3.1`,
  `veo-3.1-fast`, `seedance2`, `seedance2-mini`, `kling-2.6`, `kling-3`,
  `kling-3-turbo`, `kling-3-omni`, and `wan2.7`.
- Text-to-video, image-to-video, first/last-frame generation, video editing,
  and video upscaling to 720p, 1080p, or 1440p.
- Video editing with `seedance2`, `seedance2-mini`, `kling-3-omni`, `wan2.7`,
  and `aleph2`, including provider-specific media and keyframe inputs.
- Video and image lipsync, with `inftalk` and `ltx23` available for image
  animation.
- Audio transcription, text-to-speech with built-in speakers, voice cloning,
  and character voice generation.
- Image keywords and colors, image quality and UGC quality scores, face
  analysis, image captioning, and video keywords.
- Shared asynchronous task status, polling, timeout, cancellation, and streamed
  result downloads with safe atomic filenames.
- Local file, HTTP(S) URL, and data URI media inputs with payload validation
  before network requests.
- Human-readable and JSON output, `--jq` filtering, stable exit codes, and
  sanitized debug diagnostics.
- Named profiles, development-environment selection, environment overrides,
  Basic Auth checks, and keyring-backed credential storage.
- Generic `run` support for OpenAPI operations with live, cached, and bundled
  schemas plus local `$ref`, composed-schema, and constraint validation.
- A stdio MCP server exposing the same image, video, audio, task, analysis,
  authentication, and OpenAPI workflows as 26 structured tools.
- `everypixel` and `epx` command entry points for Python 3.10 and newer.
