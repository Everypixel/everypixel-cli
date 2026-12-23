# Everypixel CLI

Official command-line interface for the [Everypixel API](https://labs.everypixel.com/).
Generate and edit images and videos, chat with GLM-5.3, work with audio, run
visual analysis, and automate Everypixel workflows from a terminal or an MCP client.

Commands return readable terminal output by default and JSON for scripts.
The package includes a stdio MCP server for agent integrations.

[API documentation](https://labs.everypixel.com/docs) ·
[GitHub](https://github.com/everypixel/everypixel-cli) ·
[Issues](https://github.com/everypixel/everypixel-cli/issues) ·
[Changelog](CHANGELOG.md)

- [Quick start](#quick-start)
- [Images](#images), [video](#video), [audio](#lipsync-and-audio), [chat](#chat), [analysis](#visual-analysis)
- [Tasks and downloads](#async-tasks-and-downloads)
- [JSON output](#json-output) and [generic API calls](#generic-openapi-runner)
- [Authentication](#authentication) and [profiles](#configuration-profiles)
- [MCP server](#mcp-server)
- [Global options](#global-options), [exit codes](#exit-codes), [troubleshooting](#troubleshooting)

## Installation

Everypixel CLI requires Python 3.10 or newer.

```bash
pip install everypixel-cli
```

The package installs two equivalent commands:

```bash
everypixel --help
epx --help
```

## Quick Start

Create API credentials in your [Everypixel Labs account](https://labs.everypixel.com/).
Run the interactive setup and enter the client ID and secret when prompted:

```bash
everypixel auth configure
everypixel auth check
```

Generate an image and save it locally:

```bash
everypixel image generate "editorial product photo on a white background" \
  --model flux3 --download ./outputs
```

Media commands wait for completion by default. See [Tasks and downloads](#async-tasks-and-downloads)
for background jobs and [JSON output](#json-output) for scripts.

Use `--help` for command syntax. Find exact model IDs in the lists for
[images](#supported-image-models), [video](#supported-video-models),
[audio and lip sync](#supported-audio-and-lipsync-models), and
[chat](#supported-chat-models).

Examples use Bash syntax. Examples that extract IDs with `jq` require the
separate `jq` command.

## Authentication

Everypixel uses HTTP Basic Auth with the client ID as the username and the
client secret as the password. You can save credentials with `auth configure`
or provide them through environment variables:

```bash
export EVERYPIXEL_CLIENT_ID="your-client-id"
export EVERYPIXEL_CLIENT_SECRET="your-client-secret"
```

| Variable | Purpose |
| --- | --- |
| `EVERYPIXEL_CLIENT_ID` | API client ID |
| `EVERYPIXEL_CLIENT_SECRET` | API client secret |
| `EVERYPIXEL_BASE_URL` | Override the API base URL |
| `EVERYPIXEL_PROFILE` | Select a saved configuration profile |
| `NO_COLOR` | Disable colored terminal output when set |

Explicit command-line options take priority over environment variables, and
environment variables take priority over saved configuration.

Useful authentication commands:

| Command | Description |
| --- | --- |
| `everypixel auth configure` | Save credentials for the current profile |
| `everypixel auth check` | Verify the configured credentials |
| `everypixel auth whoami` | Show the active profile and credential source |
| `everypixel auth logout` | Remove credentials from the current profile |

Secrets are stored in the operating system keyring when one is available. The
CLI falls back to its user configuration file when a keyring is unavailable;
`everypixel config list` masks saved secrets in its output.

## Commands

### Balance and cost estimates

`everypixel balance` shows the account balance in USD and the owner's email.
The balance is settled; recent usage may not yet be reflected.

Add `--estimate-cost` to image, video, lipsync, transcription, or speech generation
commands to estimate the request's USD cost without creating a task or consuming
quota. Estimates include available free quota and personal rates; they do not
reserve funds. Task polling and downloads are skipped for estimate responses.

```bash
everypixel balance --output-json
everypixel image generate "a lake" --model krea2 --estimate-cost
everypixel run image_generate --input prompt="a lake" --estimate-cost --output-json
```

`run --estimate-cost` supports the same API operations, including background
removal, video matting, and video soundtrack generation. Chat, classic analysis,
and saved voice management endpoints do not support cost estimation.

### Images

| Command | Description |
| --- | --- |
| `everypixel image generate PROMPT` | Generate an image from a text prompt |
| `everypixel image edit PROMPT --image FILE` | Edit one or more images |
| `everypixel image vectorize FILE` | Convert an image to SVG |
| `everypixel image upscale` | Upscale an image, URL, or existing task result |
| `everypixel image angles --image FILE` | Change the camera angle of an image |
| `everypixel image colors --image FILE --reference FILE` | Transfer colors from a reference image |

#### Supported image models

| Commands | Family | Accepted `--model` IDs |
| --- | --- | --- |
| `image generate`, `image edit` | FLUX | `flux2`, `flux3`, `flux3.1` |
| `image generate`, `image edit` | Gemini and Nano Banana | `gemini-3.1-flash`, `gemini-3.1-flash-lite`, `gemini-3-pro`, `gemini-nano-banana-2.1`, `gemini-nano-banana-3` |
| `image generate`, `image edit` | GPT Image | `gpt-image-2`, `gpt-image-2.5-sunburst`, `gpt-image-2.6-sunburst` |
| `image generate`, `image edit` | Grok Imagine | `grok-imagine`, `grok-imagine-2`, `grok-imagine-2-low` |
| `image generate`, `image edit` | Seedream | `seedream-5`, `seedream-5-pro`, `seedream-5-flash`, `seedream-5.5` |
| `image generate`, `image edit` | WAN | `wan2.7`, `wan2.7-pro` |
| `image generate` | Krea and Recraft | `krea2` (default), `recraftv4_1_vector`, `recraftv4_1_pro_vector` |
| `image edit` | Qwen | `qwen` |
| `image upscale` | SeedVR2 and FLUX | `seedvr2` (default), `flux2` |

`image edit` defaults to `flux2`.

Examples:

```bash
everypixel image edit \
  "replace the background with a clean studio wall" \
  --image ./input.png \
  --model qwen \
  --download ./outputs

everypixel image upscale --image ./input.png --download ./outputs

everypixel image generate "a mountain icon" \
  --model recraftv4_1_vector \
  --controls '{"colors":[{"rgb":[20,100,180],"weight":1}]}' \
  --download ./outputs

everypixel image vectorize ./input.png --download ./outputs

everypixel image angles \
  --image ./input.png \
  --azimuth right \
  --elevation eye_level \
  --distance medium \
  --download ./outputs
```

Recraft V4.1 vector models (`recraftv4_1_vector`, `recraftv4_1_pro_vector`)
produce SVG files and accept optional JSON palette `--controls`. Use `--size`
to select their aspect ratio. Raster models also accept `--resolution`.

Krea 2 accepts `--quality low`
(the default) or `--quality medium`. Only Krea 2 uses `--lora-url`. To generate
a transparent image from a source image, use
`--model flux2 --style transparent --image FILE`. Use `image edit` for other
source-image workflows.
`--megapixel-ratio` applies only to `flux2` and `qwen` editing; these editing
models do not accept `--resolution`.

Use `--size portrait_5_4` for 4:5 or `--size landscape_5_4` for 5:4. For Grok,
choose one of the other size presets.

GPT Image generation and editing accept
`--quality low|medium|high` (default: `medium`); both Sunburst models also accept
`xhigh` and `max`. At `--resolution 3k`, choose `square`, `portrait_5_4`,
or `landscape_5_4`.

GPT Image 2.6 accepts `--complexity low|medium|high` and
`--output-format png|jpeg|webp|gif`; generation also accepts `svg`.
`--output-compression 0..100` applies only to JPEG/WebP. GIF accepts
`--frame-count 2..16` and `--frame-duration-ms 20..2000`; omit `--size` and
`--resolution` because GIF sizing is automatic. These controls apply only to
GPT Image 2.6.

```bash
everypixel image generate "a detailed botanical illustration" \
  --model gpt-image-2.6-sunburst --quality high --download ./outputs

everypixel image generate "a looping animation of a waving cat" \
  --model gpt-image-2.6-sunburst --output-format gif --frame-count 9 \
  --frame-duration-ms 200 --download ./outputs
```

Nano Banana 3 supports `--resolution 8k` for image generation and editing.
FLUX 3.1 accepts `--quality fast` or `--quality high` (default) and
`--resolution 1k|1.5k|2k|3k|4k` for both commands.
Nano Banana 2 Lite (`gemini-3.1-flash-lite`) uses `--resolution 1k`.
Seedream 5.5 accepts `1k`, `1.5k`, and `2k` (default) for generation and editing. Repeat
`--image` to provide multiple inputs to an editing model.

### Video

| Command | Description |
| --- | --- |
| `everypixel video generate PROMPT` | Generate video from text, frames, or references |
| `everypixel video edit` | Edit video with text and media references |
| `everypixel video upscale` | Upscale a video, URL, or existing task result |

#### Supported video models

| Commands | Accepted `--model` IDs |
| --- | --- |
| `video generate`, `video edit` | `flux3`, `flux3.1`, `gemini-omni-1.2-flash`, `kling-3-omni`, `kling-4`, `seedance2`, `seedance2-mini`, `seedance2.5`, `wan2.7` |
| `video generate` | `grok-imagine`, `grok-imagine-1.5`, `happywan`, `kling-3`, `kling-3-turbo`, `ltx23`, `minimax-h3`, `minimax-h3-turbo`, `pixverse-v7`, `wan3.0` |
| `video edit` | `aleph2` |
| `video upscale` | `seedvr2` (default), `topaz-prob-4`, `topaz-slp-2.5`, `topaz-ast-2` |
| `video translate` | `heygen-speed` (default), `heygen-precision` |

`video generate` defaults to `ltx23` and `video edit` defaults to `seedance2`.
`grok` and `grok15` are aliases for `grok-imagine` and `grok-imagine-1.5`.

| Frame options for `video generate` | Accepted `--model` IDs |
| --- | --- |
| `--image` and optional `--last-image` | `flux3`, `gemini-omni-1.2-flash`, `happywan`, `kling-4`, `ltx23`, `minimax-h3`, `minimax-h3-turbo`, `seedance2`, `seedance2-mini`, `seedance2.5`, `wan2.7`, `wan3.0` |
| `--image` | `flux3.1`, `grok-imagine`, `grok-imagine-1.5`, `pixverse-v7` |

Animate a local image or continue a video:

```bash
everypixel video generate "subtle camera movement and natural wind" \
  --image ./first-frame.png --model ltx23 --download ./outputs

everypixel video edit "continue the scene with a slow camera pan" \
  --model flux3 --video ./input.mp4 --download ./outputs
```

Generate a video with Gemini Omni 1.2 Flash, then edit the completed task:

```bash
task_id="$(
  everypixel video generate "a slow aerial shot over mountain lakes" \
    --model gemini-omni-1.2-flash --output-json | jq -er '.task_id'
)"

everypixel video edit "change the scene to sunset" \
  --model gemini-omni-1.2-flash --task-id "$task_id" --download ./outputs
```

Gemini Omni editing requires an owned Gemini Omni source task. Other editing
models accept `--task-id` as an alternative to `--video`.

Input options depend on the model:

- MiniMax and WAN 3.0 accept repeatable reference options, separately from frame inputs.
  Use `--reference-image`, `--reference-video`, and, for MiniMax, `--reference-audio`.
- HappyWan (`happywan`) generates 2–45 seconds of video from text, frames, or
  references. With `video generate`, provide either `--image` and/or
  `--last-image`, or repeat `--reference-image`, `--reference-video`, and
  `--reference-audio` as needed. A prompt is optional when media is supplied.
- Gemini Omni and Seedance generation accept frame images or `--reference-image`, separately.
  Seedance 2.5 derives the aspect ratio from the first frame.
- Grok Imagine 1.5 (`grok-imagine-1.5`) requires `--image` and supports 1080p.
- PixVerse V7 (`pixverse-v7`) supports 3–60 seconds at 480p, 720p, 1080p, or 2k.
  Supply a prompt, an opening frame, or repeatable image, video, and audio
  references. Image and video references require a prompt. An opening frame or
  audio-only references can be used without one. Use `--aspect-ratio auto`
  with visual references.
- FLUX 3.1 accepts `--quality fast|high` and `--resolution 720p|1080p|2k|4k`.
  Generate from a prompt with an optional opening frame or up to eight
  references. For editing, specify `--duration` (5–20 seconds) and a source
  with `--video` or `--task-id`. Add up to seven references with repeatable
  `--image`, `--reference-video`, or `--reference-audio` flags.
- For Kling 4 `video edit`, provide a source with `--video` or `--task-id` and repeat
  `--image` to add optional reference images.
- Aleph 2 accepts repeatable `--keyframe` JSON; inspect `video edit --help` for its fields.

See the [API documentation](https://labs.everypixel.com/docs) for each model's
accepted inputs, resolutions, and durations.

Seedance accepts `--seed` for generation and editing. For Seedance 2.5 previews,
use `--draft`; resolution defaults to 480p. Once the draft succeeds, render its
1080p final with `--draft-from-task-id` using the same command (`generate` or `edit`):

```bash
everypixel video generate "a cat walking through a garden" \
  --model seedance2.5 --draft --seed 73 --output-json

everypixel video generate --model seedance2.5 \
  --draft-from-task-id DRAFT_TASK_UUID --download ./outputs
```

Finalization accepts only the model, draft task ID, resolution (1080p), and
optional callback URL. It inherits the prompt, media, duration, aspect ratio,
seed, and audio settings from the draft. Both stages are billed as separate
tasks. `status` exposes the resolved seed, draft state, and draft expiry.

```bash
everypixel video upscale --video ./input.mp4 \
  --model topaz-prob-4 --resolution 4k --download ./outputs
```

### Lipsync and Audio

| Command | Description |
| --- | --- |
| `everypixel lipsync video` | Synchronize a video with an audio track |
| `everypixel lipsync image` | Create a lipsync video from a still image and audio |
| `everypixel audio transcribe` | Transcribe speech from an audio file |
| `everypixel audio tts-create` | Create speech with a Qwen preset or saved ElevenLabs voice |
| `everypixel audio tts-clone` | Create Qwen speech from an audio sample or saved voice |
| `everypixel audio tts-design` | Design voice previews from a description |
| `everypixel audio tts-voice` | Save audio samples or a design preview as a voice |
| `everypixel audio tts-voices` | List presets and saved voices |
| `everypixel audio tts-delete` | Delete an owned saved voice |

#### Supported audio and lipsync models

| Command | Accepted `--model` IDs |
| --- | --- |
| `audio tts-create` with Qwen presets | `qwen3` (API default) |
| `audio tts-create` with a saved ElevenLabs voice | `eleven_v4`, `eleven_v4_turbo`, `eleven_v3`, `eleven_v3_conversational`, `eleven_multilingual_v2`, `eleven_flash_v2_5` |
| `audio tts-clone` | `qwen3` (default) |
| `audio tts-design` | `qwen3` (default), `eleven_multilingual_ttv_v2`, `eleven_ttv_v3` |
| `lipsync image` | `inftalk` (default), `ltx23`, `minimax-h3-turbo` (720p), `heygen-avatar-4`, `heygen-avatar-6`, `heygen-avatar-6-turbo` |
| `lipsync video` | `inftalk` (default), `heygen-speed`, `heygen-precision` |

`audio transcribe` uses the API's transcription model. For voice management,
`tts-voice` and `tts-voices` select the provider with `--provider labs` for
Qwen or `--provider elevenlabs` for ElevenLabs.

Synchronize video, transcribe audio, or synthesize speech with a Qwen preset:

```bash
everypixel lipsync video --video ./input.mp4 --audio ./voice.mp3 \
  --download ./outputs

everypixel audio transcribe --audio ./speech.mp3 --language English \
  --download ./outputs

everypixel audio tts-create --model qwen3 --text "Hello world" \
  --speaker Ryan --style Warm --language English --download ./outputs
```

HeyGen video lipsync accepts `--model heygen-speed|heygen-precision` with
`--video` and `--audio`. Audio and video durations must differ by at most 15%.
HeyGen Avatar 4 uses `lipsync image --model heygen-avatar-4` with either
`--audio` or `--text` plus `--voice-id`. Avatar 4 options are
`--aspect-ratio`, `--expressiveness low|medium|high`, and `--resolution 720p|1080p`
(default: `1080p`); `--prompt` directs motion. Avatar 4 does not accept `--seed`.

HeyGen Avatar 6 (`heygen-avatar-6`, `heygen-avatar-6-turbo`) requires `--image`
and `--audio`. It accepts
`--resolution 1080p|2k` (default: `1080p`), preserves the photo's aspect ratio,
and supports `--expressiveness default|less` plus a motion `--prompt`
(up to 1200 characters). Text, voice ID, aspect ratio, and seed options belong
to other models.

```bash
everypixel lipsync heygen-voices --language English --limit 20

everypixel lipsync image --model heygen-avatar-4 --image ./portrait.png \
  --text "Hello!" --voice-id VOICE_ID --download ./outputs

everypixel lipsync image --model heygen-avatar-6 --image ./portrait.png \
  --audio ./voice.mp3 --resolution 2k --expressiveness less \
  --download ./outputs

everypixel video translation-languages

everypixel video translate --video ./input.mp4 --output-language Spanish \
  --model heygen-precision --download ./outputs
```

Translation creates one task for one target language. Use `--estimate-cost`
with HeyGen lipsync or translation to request a quote.

`--speaker`, `--style`, `--language`, and `--seed` are Qwen controls.
`--character` applies only to Qwen voice design. For ElevenLabs synthesis,
pass a saved ElevenLabs `--voice-id` with `tts-create`. For Qwen cloning,
pass `--audio` or a saved Qwen `--voice-id` with `tts-clone`.

Design an ElevenLabs preview, save the first preview as a voice, and use it:

```bash
preview_id="$(
  everypixel audio tts-design --model eleven_ttv_v3 \
    --prompt "A warm, calm narrator with clear diction and a relaxed pace." \
    --text "Welcome to our guided tour. Today we will explore the stories behind these photographs and the people who made them." \
    --output-json | jq -er '.result.previews[0].preview_id'
)"

voice_id="$(
  everypixel audio tts-voice --name "Narrator" --preview-id "$preview_id" \
    --output-json | jq -er '.voice.id'
)"

everypixel audio tts-create --model eleven_v3 --voice-id "$voice_id" \
  --text "Hello world" --download ./outputs
```

To save your own samples, use `tts-voice --name "My voice" --provider elevenlabs
--audio ./sample.wav`; repeat `--audio` for more samples. Qwen uses
`--provider labs` and one sample. Saved Qwen voices work with `tts-clone --voice-id`.

List saved ElevenLabs voices with `everypixel audio tts-voices --provider elevenlabs`.
See the [API documentation](https://labs.everypixel.com/docs) for text
constraints.

### Chat

#### Supported chat models

The supported model for `chat` is `glm-5.3`.

```bash
everypixel chat "Explain how a rainbow forms."
everypixel chat "Review this idea." --system "Be concise." --stream
everypixel chat "Solve this problem." --reasoning-effort high --show-reasoning
everypixel chat --input-file ./conversation.json --output-json
```

Chat uses the same credentials as other commands and requires the client's
`chat` scope. Each invocation sends one request.
Use `--input-file` for conversation history, function tools, or other API options.

```json
{
  "messages": [
    {"role": "user", "content": "What causes rainbows?"},
    {"role": "assistant", "content": "Sunlight refracts and reflects in water droplets."},
    {"role": "user", "content": "Why do the colors separate?"}
  ],
  "max_completion_tokens": 4096
}
```

A positional prompt appends a user message to the supplied history. CLI options
override matching fields in the file. `--stream` displays text as it arrives;
JSON output returns one assembled response, including reasoning, tool calls,
and usage. Function calls are returned for the caller to handle. The MCP `chat`
tool accepts the same structured request and returns a complete response.
Use `--request-timeout` to change the chat HTTP timeout (default: 240 seconds).

### Visual Analysis

Analysis commands accept HTTP(S) URLs and local files. Local files are uploaded
automatically when the endpoint supports them.

| Command | Description |
| --- | --- |
| `everypixel keywords --image FILE` | Extract image keywords |
| `everypixel quality --image FILE` | Score technical image quality |
| `everypixel quality-ugc --image FILE` | Score user-generated image quality |
| `everypixel faces --image FILE` | Detect faces in an image |
| `everypixel captioning --image FILE` | Generate an image caption |
| `everypixel video-keywords --video FILE` | Extract video keywords |

#### Models for visual analysis

The API selects the model for these commands.

```bash
everypixel keywords \
  --image ./image.jpg \
  --lang en \
  --num-keywords 10 \
  --colors \
  --output-json

everypixel captioning --image ./image.jpg --output-json
```

## Async Tasks and Downloads

Generation and media-processing commands wait for completion by default. Add
`--no-wait` to return the newly created task immediately.

```bash
everypixel image generate "minimalist poster" --no-wait --output-json
```

Use `status` for one status request and `wait` to poll until the task reaches a
terminal state:

```bash
everypixel status TASK_ID
everypixel wait TASK_ID
```

Passing `--download` always waits for a successful result before saving files:

```bash
everypixel wait TASK_ID --download ./outputs
```

`elapsed_sec` is total local waiting time; `queue_sec` estimates time until the
first observed `STARTED` response.

The API reports costs as USD strings. Pending tasks can include
`estimated_cost`, and successful tasks and chat responses can include
`billed_cost`. When Grok moderation blocks a task and the API reports a charge,
JSON output includes it in `error.details.billed_cost`. The value `"0"` means
no charge.

## Generic OpenAPI Runner

`everypixel run` calls an API operation by its OpenAPI name or `/v1/...` path.
Values passed with `--input` are parsed as JSON when possible. The CLI validates
named operations against the selected OpenAPI schema before sending a request.

```bash
everypixel run image_generate \
  --prompt "product photo" \
  --input model=flux2 \
  --input image_size=square \
  --dry-run

everypixel run image_generate --help-schema --output-json

everypixel run /v1/image_generate \
  --method POST \
  --input-file ./payload.json
```

#### Supported models for generic API calls

The selected OpenAPI schema lists the model IDs for each API operation.
To print the model IDs for image and video generation and editing with `jq`,
run the following commands.

```bash
for operation in image_generate image_edit video_generate video_edit; do
  printf '%s\n' "$operation"
  everypixel run "$operation" --help-schema --output-json \
    | jq -r '.request_body.content_types[0].schema.discriminator.mapping | keys[]'
done
```

`--help-schema` shows the operation definition. Referenced component schemas
are included in the full document returned by `docs openapi`.

`run video_soundtrack` creates a WAV soundtrack with `mmaudio` (default) or
`mirelo-sfx` (Mirelo SFX 2.1).

```bash
everypixel run video_soundtrack --input model=mirelo-sfx \
  --input video_url=./input.mp4 --prompt "Footsteps on gravel" --download ./outputs
```

The schema loader tries the live API first, then the local cache, and finally
the schema bundled with the package.

```bash
everypixel docs open
everypixel docs openapi --output-json
everypixel docs refresh
```

## JSON Output

Use `--output-json` (or `-j`) for scripts and `--jq` to select part of the
result:

```bash
everypixel keywords --image ./image.jpg --output-json
everypixel keywords --image ./image.jpg --output-json --jq .keywords
```

Handled successes and errors are written as one machine-readable JSON stream to
stdout. Human-readable errors are written to stderr. Add `--debug` when an
unexpected internal error needs sanitized stack-frame locations.

## Global Options

Global options must appear before the command they apply to.

| Option | Description |
| --- | --- |
| `--base-url URL` | Override the API base URL for one invocation |
| `--profile NAME` | Use a saved configuration profile |
| `--output human\|json` | Select the output format |
| `--output-json`, `-j` | Shortcut for JSON output |
| `--jq EXPRESSION` | Filter JSON output |
| `--wait`, `--no-wait` | Control async task polling |
| `--timeout SECONDS` | Set the polling timeout (default: 30 minutes) |
| `--poll-interval SECONDS` | Set the delay between status requests |
| `--download DIRECTORY`, `-d DIRECTORY` | Download completed result files |
| `--no-color` | Disable colored terminal output |
| `--debug` | Include sanitized diagnostic locations for internal errors |

Operation commands also accept common options such as `--download`, `--no-wait`,
and `--output-json` after the command. Run `everypixel COMMAND --help` for the
exact syntax.

## Configuration Profiles

Profiles keep credentials and settings separate for different accounts or
projects. Most users can stay on the `default` profile.

```bash
everypixel config profile create project-a
everypixel config profile use project-a
everypixel auth configure
everypixel config list
```

Select a profile for one invocation without changing the active profile:

```bash
everypixel --profile project-a auth check
```

## MCP Server

Everypixel CLI includes an MCP server for Claude Desktop, Claude Code, Cursor,
VS Code, and other clients that support MCP over stdio:

```bash
everypixel mcp serve
```

Example client configuration:

```json
{
  "mcpServers": {
    "everypixel": {
      "command": "everypixel",
      "args": ["mcp", "serve"],
      "env": {
        "EVERYPIXEL_CLIENT_ID": "your-client-id",
        "EVERYPIXEL_CLIENT_SECRET": "your-client-secret"
      }
    }
  }
}
```

The MCP client launches the command as a subprocess; no HTTP port is opened.
Local media and download paths use the subprocess working directory and
filesystem permissions.

## Shell Completion

Install completion for the current shell:

```bash
everypixel --install-completion
```

Or print the completion script for manual setup:

```bash
everypixel --show-completion
```

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | General error |
| `2` | Local argument or validation error |
| `3` | Configuration or authentication error |
| `4` | API, remote service, or task failure |
| `5` | File read/write or result download error |
| `6` | Result processing, jq, or serialization error |

## Troubleshooting

- Authentication failure: run `everypixel auth check`, then configure the
  credentials again if needed.
- Wait timeout: increase the global timeout, for example
  `everypixel --timeout 7200 wait TASK_ID`.
- Invalid media: pass an existing local file, an HTTP(S) URL, or a supported
  data URI.
- File not found: use an absolute path or run the command from the directory
  containing the file.
- Download failure: verify that the output directory is writable and retry with
  `everypixel wait TASK_ID --download ./outputs`.
- No color: pass `--no-color` or set `NO_COLOR=1`.

## License

[MIT](LICENSE)
