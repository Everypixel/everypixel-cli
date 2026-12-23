"""Pydantic payload schemas for common generation commands.

These models validate CLI parameters before a request is sent to the API:
media sources, model limits, enum values, and numeric ranges.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, get_args
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)


ImageSize = Literal[
    "square",
    "portrait_3_2",
    "portrait_4_3",
    "portrait_5_4",
    "portrait_16_9",
    "landscape_3_2",
    "landscape_4_3",
    "landscape_5_4",
    "landscape_16_9",
]
ImageStyle = Literal["portrait", "transparent"]
ImageResolution = Literal["1k", "2k", "3k", "4k"]
Seedream55Resolution = Literal["1k", "1.5k", "2k"]
NanoBanana3Resolution = Literal["1k", "2k", "4k", "8k"]
IMAGE_5_4_SIZES = frozenset({"portrait_5_4", "landscape_5_4"})
ImageQuality = Literal["low", "medium", "high", "xhigh", "max"]
Flux31Quality = Literal["fast", "high"]
DEFAULT_KREA2_QUALITY: Literal["low"] = "low"
GPTImageModel = Literal[
    "gpt-image-2", "gpt-image-2.5-sunburst", "gpt-image-2.6-sunburst"
]
RasterImageGenerateModel = Literal[
    GPTImageModel,
    "flux3",
    "flux3.1",
    "krea2",
    "wan2.7",
    "wan2.7-pro",
    "flux2",
    "grok",
    "grok-imagine",
    "grok-imagine-2",
    "grok-imagine-2-low",
    "gemini-3.1-flash",
    "gemini-nano-banana-2.1",
    "gemini-nano-banana-3",
    "gemini-3.1-flash-lite",
    "gemini-3-pro",
    "seedream-5-pro",
    "seedream-5-flash",
    "seedream-5",
    "seedream-5.5",
]
ImageEditModel = Literal[
    GPTImageModel,
    "flux3",
    "flux3.1",
    "flux2",
    "qwen",
    "wan2.7",
    "wan2.7-pro",
    "grok",
    "grok-imagine",
    "grok-imagine-2",
    "grok-imagine-2-low",
    "gemini-3.1-flash",
    "gemini-nano-banana-2.1",
    "gemini-nano-banana-3",
    "gemini-3.1-flash-lite",
    "gemini-3-pro",
    "seedream-5-pro",
    "seedream-5-flash",
    "seedream-5",
    "seedream-5.5",
]

RecraftVectorModel = Literal["recraftv4_1_vector", "recraftv4_1_pro_vector"]
ImageGenerateModel = Literal[RasterImageGenerateModel, RecraftVectorModel]
GPT_IMAGE_MODEL_QUALITIES = {
    "gpt-image-2": ("low", "medium", "high"),
    "gpt-image-2.5-sunburst": ("low", "medium", "high", "xhigh", "max"),
    "gpt-image-2.6-sunburst": ("low", "medium", "high", "xhigh", "max"),
}
ImageEditMedia = Annotated[list[str], Field(min_length=1, max_length=16)]


class TaskResponse(BaseModel):
    """Standard API response when an async task is created."""

    task_id: str
    status: str = "PENDING"
    result: Any | None = None
    queue: int | None = None
    error: str | None = None
    estimated_cost: str | None = None
    billed_cost: str | None = None


def normalize_grok_model(value: Any) -> Any:
    """Preserve public Grok aliases while sending canonical model names."""

    if isinstance(value, dict) and value.get("model") in ("grok", "grok15"):
        return {
            **value,
            "model": {"grok": "grok-imagine", "grok15": "grok-imagine-1.5"}[
                value["model"]
            ],
        }
    return value


def normalize_image_quality(value: Any, *, allow_krea2: bool = False) -> Any:
    """Apply quality defaults and validate the selected model's quality contract."""

    if not isinstance(value, dict):
        return value
    value = dict(value)
    model = value.get("model")
    if model != "gpt-image-2.6-sunburst" and value.keys() & {
        "complexity",
        "output_format",
        "output_compression",
        "frame_count",
        "frame_duration_ms",
    }:
        raise ValueError(
            "Output controls and complexity require GPT Image 2.6 Sunburst"
        )
    if isinstance(model, str) and model in GPT_IMAGE_MODEL_QUALITIES:
        quality = value.get("quality", "medium")
        if quality not in GPT_IMAGE_MODEL_QUALITIES[model]:
            raise ValueError(f"quality {quality} is not supported by model {model}")
        value["quality"] = quality
        return value
    if allow_krea2 and model == "krea2":
        value.setdefault("quality", DEFAULT_KREA2_QUALITY)
        return value
    if "quality" in value and model != "flux3.1":
        models = (
            "GPT Image, FLUX 3.1, and Krea 2"
            if allow_krea2
            else "GPT Image and FLUX 3.1"
        )
        raise ValueError(f"quality is supported only by {models} models")
    return value


class RecraftColor(BaseModel):
    rgb: tuple[
        Annotated[int, Field(ge=0, le=255)],
        Annotated[int, Field(ge=0, le=255)],
        Annotated[int, Field(ge=0, le=255)],
    ]
    weight: float | None = Field(default=None, ge=0, le=1)


class RecraftControls(BaseModel):
    model_config = ConfigDict(extra="forbid")

    colors: list[RecraftColor] = Field(default_factory=list, max_length=12)
    background_color: RecraftColor | None = None

    @model_validator(mode="after")
    def validate_weights(self) -> "RecraftControls":
        if sum(color.weight or 0 for color in self.colors) > 1:
            raise ValueError("The sum of Recraft color weights must not exceed 1")
        return self


class RecraftGeneratePayload(BaseModel):
    """Vector generation uses size and palette controls instead of raster options."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=10_000)
    model: RecraftVectorModel = "recraftv4_1_vector"
    image_size: ImageSize = "square"
    seed: int = Field(default=-1, ge=-1, le=4_294_967_295)
    controls: RecraftControls | None = None
    callback_url: HttpUrl | None = None


class ImageVectorizePayload(BaseModel):
    image_url: str
    callback_url: HttpUrl | None = None

    @model_validator(mode="after")
    def validate_image(self) -> "ImageVectorizePayload":
        validate_frame_inputs(self.image_url, None)
        return self


class _ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    callback_url: HttpUrl | None = None
    seed: int = -1


class _ImageGenerateRequest(_ImageRequest):
    image_size: ImageSize = "square"


class _TextOnlyImageGenerateRequest(_ImageGenerateRequest):
    @model_validator(mode="before")
    @classmethod
    def reject_reference_image(cls, values: Any) -> Any:
        if isinstance(values, dict) and values.get("image_url") is not None:
            raise ValueError(
                "image_url is not supported for this model; use image edit"
            )
        return values


class _ImageEditRequest(_ImageRequest):
    image_urls: list[str] = Field(min_length=1)
    image_size: ImageSize | None = None

    @field_validator("image_urls")
    @classmethod
    def validate_images(cls, values: list[str]) -> list[str]:
        for value in values:
            validate_frame_inputs(value, None)
        return values


class _LocalImageGenerateRequest(_ImageGenerateRequest):
    resolution: ImageResolution = "1k"
    image_url: str | None = None
    lora_url: HttpUrl | None = None

    @field_validator("image_url")
    @classmethod
    def validate_image(cls, value: str | None) -> str | None:
        validate_frame_inputs(value, None)
        return value


class Krea2ImageGeneratePayload(_LocalImageGenerateRequest):
    model: Literal["krea2"]
    resolution: Literal["1k", "2k"] = "1k"
    quality: Literal["low", "medium"] = DEFAULT_KREA2_QUALITY
    style: Literal["portrait"] = "portrait"

    @field_validator("style", mode="before")
    @classmethod
    def default_style(cls, value: Any) -> Any:
        return "portrait" if value is None else value


class Flux2ImageGeneratePayload(_LocalImageGenerateRequest):
    model: Literal["flux2"] = "flux2"
    style: Literal["transparent"] | None = None


class Flux2ImageEditPayload(_ImageEditRequest):
    model: Literal["flux2"] = "flux2"
    image_urls: list[str] = Field(min_length=1, max_length=5)
    megapixel_ratio: float = Field(default=1.0, ge=0.5, le=1.5)


class QwenImageEditPayload(_ImageEditRequest):
    model: Literal["qwen"] = "qwen"
    image_urls: list[str] = Field(min_length=1, max_length=3)
    megapixel_ratio: float = Field(default=1.0, ge=0.5, le=1.5)


class Flux3ImageGeneratePayload(_TextOnlyImageGenerateRequest):
    model: Literal["flux3"] = "flux3"
    resolution: Literal["1k", "2k", "4k"] = "1k"


class Flux3ImageEditPayload(_ImageEditRequest):
    model: Literal["flux3"] = "flux3"
    resolution: Literal["1k", "2k", "4k"] = "1k"
    image_urls: list[str] = Field(min_length=1, max_length=10)


class _Flux31ImageSettings(_ImageRequest):
    prompt: str = Field(min_length=1)
    quality: Flux31Quality = "high"
    resolution: Literal["1k", "1.5k", "2k", "3k", "4k"] = "1k"


class Flux31ImageGeneratePayload(_Flux31ImageSettings, _TextOnlyImageGenerateRequest):
    model: Literal["flux3.1"]


class Flux31ImageEditPayload(_Flux31ImageSettings, _ImageEditRequest):
    model: Literal["flux3.1"]
    image_urls: list[str] = Field(min_length=1, max_length=10)


def _validate_grok_image_size(value: ImageSize | None) -> ImageSize | None:
    if value in IMAGE_5_4_SIZES:
        raise ValueError("Grok does not support 4:5 or 5:4 image sizes")
    return value


class GrokImageGeneratePayload(_ImageGenerateRequest):
    model: Literal["grok-imagine", "grok-imagine-2", "grok-imagine-2-low"] = (
        "grok-imagine"
    )
    resolution: Literal["1k", "2k"] = "1k"

    validate_output_size = field_validator("image_size")(_validate_grok_image_size)


class GrokImageEditPayload(_ImageEditRequest):
    model: Literal["grok-imagine", "grok-imagine-2", "grok-imagine-2-low"] = (
        "grok-imagine"
    )
    resolution: Literal["1k", "2k"] = "1k"
    image_urls: list[str] = Field(min_length=1, max_length=3)

    validate_output_size = field_validator("image_size")(_validate_grok_image_size)


class GeminiImageGeneratePayload(_ImageGenerateRequest):
    model: Literal["gemini-3.1-flash", "gemini-nano-banana-2.1", "gemini-3-pro"] = (
        "gemini-3.1-flash"
    )
    resolution: Literal["1k", "2k", "4k"] = "1k"


class GeminiImageEditPayload(_ImageEditRequest):
    model: Literal["gemini-3.1-flash", "gemini-nano-banana-2.1", "gemini-3-pro"] = (
        "gemini-3.1-flash"
    )
    resolution: Literal["1k", "2k", "4k"] = "1k"
    image_urls: list[str] = Field(min_length=1, max_length=14)


class NanoBanana3ImageGeneratePayload(_TextOnlyImageGenerateRequest):
    model: Literal["gemini-nano-banana-3"] = "gemini-nano-banana-3"
    resolution: NanoBanana3Resolution = "1k"


class NanoBanana3ImageEditPayload(_ImageEditRequest):
    model: Literal["gemini-nano-banana-3"] = "gemini-nano-banana-3"
    resolution: NanoBanana3Resolution = "1k"
    image_urls: list[str] = Field(min_length=1, max_length=14)


class GeminiFlashLiteImageGeneratePayload(_ImageGenerateRequest):
    model: Literal["gemini-3.1-flash-lite"] = "gemini-3.1-flash-lite"
    resolution: Literal["1k"] = "1k"


class GeminiFlashLiteImageEditPayload(_ImageEditRequest):
    model: Literal["gemini-3.1-flash-lite"] = "gemini-3.1-flash-lite"
    resolution: Literal["1k"] = "1k"
    image_urls: list[str] = Field(min_length=1, max_length=14)


class SeedreamImageGeneratePayload(_TextOnlyImageGenerateRequest):
    model: Literal["seedream-5-pro", "seedream-5-flash"] = "seedream-5-pro"
    resolution: Literal["1k", "2k"] = "2k"


class SeedreamImageEditPayload(_ImageEditRequest):
    model: Literal["seedream-5-pro", "seedream-5-flash"] = "seedream-5-pro"
    resolution: Literal["1k", "2k"] = "2k"
    image_urls: list[str] = Field(min_length=1, max_length=10)


class Seedream5ImageGeneratePayload(_TextOnlyImageGenerateRequest):
    model: Literal["seedream-5"] = "seedream-5"
    resolution: Literal["2k", "3k", "4k"] = "2k"


class Seedream5ImageEditPayload(_ImageEditRequest):
    model: Literal["seedream-5"] = "seedream-5"
    resolution: Literal["2k", "3k", "4k"] = "2k"
    image_urls: list[str] = Field(min_length=1, max_length=14)


class Seedream55ImageGeneratePayload(_TextOnlyImageGenerateRequest):
    model: Literal["seedream-5.5"] = "seedream-5.5"
    resolution: Seedream55Resolution = "2k"


class Seedream55ImageEditPayload(_ImageEditRequest):
    model: Literal["seedream-5.5"] = "seedream-5.5"
    resolution: Seedream55Resolution = "2k"
    image_urls: list[str] = Field(min_length=1, max_length=10)


class _WanImageSettings(BaseModel):
    prompt: str = Field(min_length=1, max_length=5000)
    seed: int = Field(default=-1, ge=-1, le=2_147_483_647)


class Wan27ImageGeneratePayload(_WanImageSettings, _TextOnlyImageGenerateRequest):
    model: Literal["wan2.7"] = "wan2.7"
    resolution: Literal["1k", "2k"] = "2k"


class Wan27ProImageGeneratePayload(_WanImageSettings, _TextOnlyImageGenerateRequest):
    model: Literal["wan2.7-pro"] = "wan2.7-pro"
    resolution: Literal["1k", "2k", "4k"] = "2k"


class Wan27ImageEditPayload(_WanImageSettings, _ImageEditRequest):
    model: Literal["wan2.7", "wan2.7-pro"] = "wan2.7"
    resolution: Literal["1k", "2k"] = "2k"
    image_urls: list[str] = Field(min_length=1, max_length=9)


class _GPTImageGenerateRequest(_TextOnlyImageGenerateRequest):
    resolution: Literal["1k", "2k", "3k"] = "1k"
    quality: ImageQuality = "medium"

    @model_validator(mode="after")
    def validate_3k_image_size(self) -> "_GPTImageGenerateRequest":
        if (
            self.resolution == "3k"
            and self.image_size != "square"
            and self.image_size not in IMAGE_5_4_SIZES
        ):
            raise ValueError(
                "GPT Image 3k supports square, portrait_5_4, and landscape_5_4"
            )
        return self


class _GPTImageEditRequest(_GPTImageGenerateRequest, _ImageEditRequest):
    image_urls: list[str] = Field(min_length=1, max_length=16)
    image_size: ImageSize = "square"

    @field_validator("image_size", mode="before")
    @classmethod
    def default_size(cls, value: Any) -> Any:
        return "square" if value is None else value


class GPTImage2GeneratePayload(_GPTImageGenerateRequest):
    model: Literal["gpt-image-2"] = "gpt-image-2"
    quality: Literal["low", "medium", "high"] = "medium"


class GPTImage2EditPayload(_GPTImageEditRequest):
    model: Literal["gpt-image-2"] = "gpt-image-2"
    quality: Literal["low", "medium", "high"] = "medium"


class GPTImage25GeneratePayload(_GPTImageGenerateRequest):
    model: Literal["gpt-image-2.5-sunburst"] = "gpt-image-2.5-sunburst"


class GPTImage25EditPayload(_GPTImageEditRequest):
    model: Literal["gpt-image-2.5-sunburst"] = "gpt-image-2.5-sunburst"


class GPTImage26GeneratePayload(_GPTImageGenerateRequest):
    """GPT Image 2.6 has dedicated output and animation controls."""

    model: Literal["gpt-image-2.6-sunburst"] = "gpt-image-2.6-sunburst"
    complexity: Literal["low", "medium", "high"] | None = None
    output_format: Literal["png", "jpeg", "webp", "gif", "svg"] = "png"
    output_compression: int | None = Field(default=None, ge=0, le=100, strict=True)
    frame_count: int | None = Field(default=None, ge=2, le=16, strict=True)
    frame_duration_ms: int | None = Field(default=None, ge=20, le=2000, strict=True)

    @model_validator(mode="after")
    def validate_output(self) -> "GPTImage26GeneratePayload":
        if self.output_compression is not None and self.output_format not in {
            "jpeg",
            "webp",
        }:
            raise ValueError("output_compression requires jpeg or webp output_format")
        if self.output_format != "gif" and (
            self.frame_count is not None or self.frame_duration_ms is not None
        ):
            raise ValueError(
                "frame_count and frame_duration_ms require gif output_format"
            )
        if self.output_format == "gif" and self.model_fields_set & {
            "resolution",
            "image_size",
        }:
            raise ValueError(
                "GIF uses automatic frame sizing; omit resolution and image_size"
            )
        return self


class GPTImage26EditPayload(GPTImage26GeneratePayload, _GPTImageEditRequest):
    image_size: ImageSize = "square"
    image_urls: ImageEditMedia
    output_format: Literal["png", "jpeg", "webp", "gif"] = "png"

    @field_validator("image_size", mode="before")
    @classmethod
    def default_size(cls, value: Any) -> Any:
        return "square" if value is None else value


def normalize_image_generate_model(values: dict[str, Any]) -> dict[str, Any]:
    """Resolve the server's implicit model for generic requests."""
    if "model" not in values:
        if values.get("style") == "transparent":
            return {**values, "model": "flux2"}
        return {"quality": "low", **values, "model": "krea2"}
    return values


def normalize_image_generate(values: Any) -> Any:
    return normalize_image_quality(normalize_grok_model(values), allow_krea2=True)


def normalize_image_edit(values: Any) -> Any:
    values = normalize_image_quality(normalize_grok_model(values))
    if isinstance(values, dict) and "model" not in values:
        values = {**values, "model": "flux2"}
    return values


ImageGeneratePayload = Annotated[
    Krea2ImageGeneratePayload
    | Flux2ImageGeneratePayload
    | Flux3ImageGeneratePayload
    | Flux31ImageGeneratePayload
    | GrokImageGeneratePayload
    | GeminiImageGeneratePayload
    | NanoBanana3ImageGeneratePayload
    | GeminiFlashLiteImageGeneratePayload
    | SeedreamImageGeneratePayload
    | Seedream5ImageGeneratePayload
    | Seedream55ImageGeneratePayload
    | Wan27ImageGeneratePayload
    | Wan27ProImageGeneratePayload
    | RecraftGeneratePayload
    | GPTImage2GeneratePayload
    | GPTImage25GeneratePayload
    | GPTImage26GeneratePayload,
    Discriminator("model"),
    BeforeValidator(normalize_image_generate),
]
ImageEditPayload = Annotated[
    Flux2ImageEditPayload
    | QwenImageEditPayload
    | Flux3ImageEditPayload
    | Flux31ImageEditPayload
    | GrokImageEditPayload
    | GeminiImageEditPayload
    | NanoBanana3ImageEditPayload
    | GeminiFlashLiteImageEditPayload
    | SeedreamImageEditPayload
    | Seedream5ImageEditPayload
    | Seedream55ImageEditPayload
    | Wan27ImageEditPayload
    | GPTImage2EditPayload
    | GPTImage25EditPayload
    | GPTImage26EditPayload,
    Discriminator("model"),
    BeforeValidator(normalize_image_edit),
]


class _StrictChatPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ChatFunctionCall(_StrictChatPayload):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    arguments: str


class ChatToolCall(_StrictChatPayload):
    id: str = Field(min_length=1)
    type: Literal["function"]
    function: ChatFunctionCall


class ChatTextPart(_StrictChatPayload):
    type: Literal["text"]
    text: str


class ChatMessage(_StrictChatPayload):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[ChatTextPart] | None = None
    name: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"
    )
    reasoning_content: str | None = None
    tool_calls: list[ChatToolCall] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def validate_role(self) -> "ChatMessage":
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError(
                "content is required unless the assistant returns tool_calls"
            )
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("tool_call_id belongs to tool messages")
        if self.role != "assistant" and (
            self.tool_calls is not None or self.reasoning_content is not None
        ):
            raise ValueError(
                "tool_calls and reasoning_content belong to assistant messages"
            )
        return self


class ChatFunction(_StrictChatPayload):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class ChatTool(_StrictChatPayload):
    type: Literal["function"]
    function: ChatFunction


class ChatThinking(_StrictChatPayload):
    type: Literal["enabled"] = "enabled"
    clear_thinking: bool | None = None


class ChatStreamOptions(_StrictChatPayload):
    include_usage: bool = False


class ChatResponseFormat(_StrictChatPayload):
    type: Literal["text", "json_object"]


class ChatRequest(_StrictChatPayload):
    """Public GLM chat contract shared by specialized, generic, and MCP callers."""

    model: Literal["glm-5.3"]
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    stream_options: ChatStreamOptions | None = None
    tool_stream: bool = False
    tools: list[ChatTool] | None = Field(default=None, min_length=1, max_length=128)
    tool_choice: Literal["auto"] | None = None
    thinking: ChatThinking | None = None
    reasoning_effort: Literal["low", "high", "max"] | None = None
    temperature: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    top_p: float | None = Field(default=None, ge=0.01, le=1, allow_inf_nan=False)
    do_sample: bool | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=131072)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=131072)
    stop: str | Annotated[list[str], Field(min_length=1, max_length=1)] | None = None
    response_format: ChatResponseFormat | None = None
    n: int = Field(default=1, ge=1, le=1)
    user: str | None = Field(default=None, min_length=6, max_length=128)

    @model_validator(mode="after")
    def validate_options(self) -> "ChatRequest":
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("Use only one of max_tokens and max_completion_tokens")
        if (self.tool_stream or self.stream_options is not None) and not self.stream:
            raise ValueError("tool_stream and stream_options require stream=true")
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires tools")
        if not any(message.role in ("user", "tool") for message in self.messages):
            raise ValueError("messages must contain a user or tool message")
        return self


CommonVideoResolution = Literal["360p", "480p", "720p"]
CommonVideoAspectRatio = Literal["16:9", "9:16", "1:1"]
Seedance2VideoResolution = Literal["480p", "720p", "1080p", "4k"]
Seedance2VideoAspectRatio = Literal["16:9", "4:3", "1:1", "3:4", "9:16", "21:9"]
Wan27VideoResolution = Literal["720p", "1080p"]
Wan27VideoAspectRatio = Literal["16:9", "9:16", "1:1", "4:3", "3:4"]
OmniVideoResolution = Literal["720p", "1080p", "4k"]
OmniVideoAspectRatio = Literal["16:9", "9:16"]
Aleph2AspectRatio = Literal["16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16", "21:9"]
VideoGenerateModel = Literal[
    "minimax-h3-turbo",
    "minimax-h3",
    "ltx23",
    "grok",
    "grok15",
    "grok-imagine",
    "grok-imagine-1.5",
    "flux3",
    "flux3.1",
    "gemini-omni-1.2-flash",
    "seedance2",
    "seedance2-mini",
    "seedance2.5",
    "kling-3",
    "kling-3-turbo",
    "kling-3-omni",
    "kling-4",
    "wan2.7",
    "wan3.0",
    "happywan",
    "pixverse-v7",
]
VideoEditModel = Literal[
    "gemini-omni-1.2-flash",
    "seedance2",
    "seedance2-mini",
    "seedance2.5",
    "kling-3-omni",
    "kling-4",
    "wan2.7",
    "aleph2",
    "flux3",
    "flux3.1",
]
VideoGenerateResolution = Literal["360p", "480p", "720p", "768p", "1080p", "2k", "4k"]
VideoEditResolution = Literal["480p", "720p", "1080p", "2k", "4k"]
VideoGenerateAspectRatio = Literal[
    "16:9",
    "4:3",
    "1:1",
    "3:4",
    "9:16",
    "21:9",
    "2:1",
    "7:4",
    "4:7",
    "adaptive",
    "auto",
    "9:21",
    "2:3",
    "3:2",
]
Flux3VideoAspectRatio = Literal["21:9", "2:1", "16:9", "4:3", "1:1", "3:4", "9:16"]
Flux31VideoAspectRatio = Literal["auto", Flux3VideoAspectRatio, "9:21"]
VideoEditAspectRatio = Literal[Aleph2AspectRatio, Flux31VideoAspectRatio]
VideoGenerateDuration = Annotated[int, Field(ge=1, le=60)]
VideoEditDuration = Annotated[int, Field(ge=2, le=30)]
PublicFigureThreshold = Literal["auto", "low"]


class _StrictVideoPayload(BaseModel):
    """Reject fields that do not belong to the selected API model."""

    model_config = ConfigDict(extra="forbid")


class MiniMaxH3VideoGenRequest(_StrictVideoPayload):
    prompt: str = Field(min_length=1)
    model: Literal["minimax-h3-turbo", "minimax-h3"] = "minimax-h3-turbo"
    duration: int = Field(ge=3, le=15)
    resolution: Literal["768p"] = "768p"
    aspect_ratio: Literal["7:4", "4:7", "1:1"] = "7:4"
    seed: int = Field(default=-1, ge=-1, le=18_446_744_073_709_551_615)
    image_url: str | None = None
    image_last_url: str | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=9)
    reference_video_urls: list[str] = Field(default_factory=list, max_length=3)
    reference_audio_urls: list[str] = Field(default_factory=list, max_length=3)
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "MiniMaxH3VideoGenRequest":
        if not self.prompt.strip():
            raise ValueError("prompt must not be blank")
        validate_frame_inputs(self.image_url, self.image_last_url)
        validate_reference_inputs(self.reference_image_urls, [])
        for media_type, values in (
            ("video", self.reference_video_urls),
            ("audio", self.reference_audio_urls),
        ):
            for value in values:
                if value.startswith("data:"):
                    if not re.fullmatch(
                        rf"data:{media_type}/[a-zA-Z0-9.+\-]+;base64,[A-Za-z0-9+/]+=*",
                        value,
                    ):
                        raise ValueError(
                            f"reference_{media_type}_urls requires {media_type} "
                            "base64 data URIs"
                        )
                else:
                    HttpUrl(value)
        references = (
            self.reference_image_urls
            or self.reference_video_urls
            or self.reference_audio_urls
        )
        if references and (self.image_url or self.image_last_url):
            raise ValueError("Frame images and reference media cannot be combined")
        return self


class LTX23VideoGenRequest(_StrictVideoPayload):
    prompt: str
    model: Literal["ltx23"] = "ltx23"
    duration: int = Field(ge=1, le=10)
    resolution: CommonVideoResolution = "720p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    image_url: str | None = None
    image_last_url: str | None = None
    seed: int = -1
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_frames(self) -> "LTX23VideoGenRequest":
        validate_frame_inputs(self.image_url, self.image_last_url)
        return self


class GrokVideoGenRequest(_StrictVideoPayload):
    prompt: str
    model: Literal["grok-imagine"] = "grok-imagine"
    duration: int = Field(ge=1, le=15)
    resolution: Literal["480p", "720p"] = "480p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    image_url: str | None = None
    callback_url: str | None = None


class Grok15VideoGenRequest(_StrictVideoPayload):
    prompt: str
    model: Literal["grok-imagine-1.5"] = "grok-imagine-1.5"
    duration: int = Field(ge=1, le=15)
    resolution: Literal["480p", "720p", "1080p"] = "480p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    image_url: str = Field(min_length=1)
    callback_url: str | None = None


class OmniVideoGenRequest(_StrictVideoPayload):
    prompt: str = Field(min_length=1)
    model: Literal["gemini-omni-1.2-flash"] = "gemini-omni-1.2-flash"
    duration: int = Field(default=8, ge=3, le=15)
    resolution: OmniVideoResolution = "720p"
    aspect_ratio: OmniVideoAspectRatio = "16:9"
    image_url: str | None = None
    image_last_url: str | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=6)
    callback_url: HttpUrl | None = None

    @model_validator(mode="after")
    def validate_frames(self) -> "OmniVideoGenRequest":
        if self.image_last_url and self.duration > 10:
            raise ValueError("This Omni generation mode supports at most 10 seconds")
        for value in (self.image_url, self.image_last_url):
            if value is not None and not value.startswith(
                ("http://", "https://", "data:image/")
            ):
                raise ValueError(
                    "Omni frame input must be an HTTP(S) URL or image data URI"
                )
        for value in self.reference_image_urls:
            if not value.startswith(("http://", "https://", "data:image/")):
                raise ValueError(
                    "Omni reference image must be an HTTP(S) URL or image data URI"
                )
        if self.image_last_url and not self.image_url:
            raise ValueError("Omni image_last_url requires image_url")
        if self.reference_image_urls and (self.image_url or self.image_last_url):
            raise ValueError(
                "Omni reference_image_urls cannot be combined with frame images"
            )
        return self


class Seedance2BaseVideoRequest(_StrictVideoPayload):
    prompt: str = ""
    model: Literal["seedance2", "seedance2-mini", "seedance2.5"] = "seedance2"
    duration: int = Field(default=5, ge=4, le=30)
    resolution: Seedance2VideoResolution = "720p"
    aspect_ratio: Seedance2VideoAspectRatio = "16:9"
    generate_audio: bool = True
    seed: int = Field(default=-1, ge=-1, le=2_147_483_647)
    draft: bool = False
    draft_from_task_id: UUID | None = None
    callback_url: HttpUrl | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_draft_request(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        values = dict(values)
        if values.get("draft_from_task_id"):
            allowed = {"model", "draft_from_task_id", "resolution", "callback_url"}
            if values.keys() - allowed:
                raise ValueError(
                    "Draft finalization accepts only model, draft_from_task_id, "
                    "resolution and callback_url"
                )
            if values.get("model") != "seedance2.5":
                raise ValueError("Draft finalization requires seedance2.5")
            values.setdefault("resolution", "1080p")
            if values["resolution"] != "1080p":
                raise ValueError("Draft finalization supports only 1080p")
        else:
            if "prompt" not in values:
                raise ValueError("prompt is required")
            if values.get("draft"):
                values.setdefault("resolution", "480p")
        return values

    @model_validator(mode="after")
    def validate_model_resolution(self) -> "Seedance2BaseVideoRequest":
        if self.draft and (self.model != "seedance2.5" or self.resolution != "480p"):
            raise ValueError("Draft mode requires seedance2.5 and 480p")
        if self.model != "seedance2.5" and self.duration > 15:
            raise ValueError(f"{self.model} supports duration from 4 to 15 seconds")
        if self.model == "seedance2.5" and self.resolution == "4k":
            raise ValueError("seedance2.5 supports only 480p, 720p, and 1080p")
        if self.model == "seedance2-mini" and self.resolution not in {
            "480p",
            "720p",
        }:
            raise ValueError("seedance2-mini supports only 480p and 720p")
        return self


class ProviderContentImageUrl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if value.startswith("data:"):
            if not re.fullmatch(
                r"data:image/[a-zA-Z0-9.+\-]+;base64,[A-Za-z0-9+/]+=*", value
            ):
                raise ValueError("image_url requires an image base64 data URI")
            return value
        return str(HttpUrl(value))


class Seedance2GenerationImage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["image_url"] = "image_url"
    role: Literal["first_frame", "last_frame", "reference_image"] = "first_frame"
    image_url: ProviderContentImageUrl


class Seedance2VideoGenRequest(Seedance2BaseVideoRequest):
    content: list[Seedance2GenerationImage] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_images(self) -> "Seedance2VideoGenRequest":
        roles = [item.role for item in self.content]
        first_count = roles.count("first_frame")
        last_count = roles.count("last_frame")
        reference_count = roles.count("reference_image")
        if first_count > 1 or last_count > 1:
            raise ValueError("Provide at most one first_frame and one last_frame")
        if last_count and not first_count:
            raise ValueError("last_frame requires first_frame")
        if reference_count and (first_count or last_count):
            raise ValueError(
                "first_frame/last_frame cannot be mixed with reference_image"
            )
        max_references = 30 if self.model == "seedance2.5" else 9
        if reference_count > max_references:
            raise ValueError(
                f"{self.model} supports at most {max_references} reference images"
            )
        return self


class KlingV3VideoGenRequest(_StrictVideoPayload):
    prompt: str
    model: Literal["kling-3"] = "kling-3"
    duration: int = Field(default=5, ge=3, le=15)
    resolution: Literal["720p", "1080p", "4k"] = "1080p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    generate_audio: bool = True
    callback_url: str | None = None


class KlingV3TurboVideoGenRequest(_StrictVideoPayload):
    prompt: str
    model: Literal["kling-3-turbo"] = "kling-3-turbo"
    duration: int = Field(default=5, ge=3, le=15)
    resolution: Literal["720p", "1080p"] = "720p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    generate_audio: Literal[False] = False
    callback_url: str | None = None


class KlingV3OmniVideoGenRequest(_StrictVideoPayload):
    prompt: str
    model: Literal["kling-3-omni"] = "kling-3-omni"
    duration: int = Field(default=5, ge=3, le=15)
    resolution: Literal["720p", "1080p", "4k"] = "1080p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    generate_audio: bool = True
    callback_url: str | None = None


class _KlingV4VideoRequest(_StrictVideoPayload):
    model: Literal["kling-4"] = "kling-4"
    prompt: str = Field(min_length=1, max_length=2500)
    duration: int = Field(default=5, ge=3, le=30)
    resolution: Literal["720p", "1080p", "4k"] = "720p"
    callback_url: HttpUrl | None = None


class KlingV4VideoGenRequest(_KlingV4VideoRequest):
    aspect_ratio: Literal["16:9", "9:16", "1:1", "21:9"] = "16:9"
    image_url: str | None = None
    image_last_url: str | None = None

    @model_validator(mode="after")
    def validate_frames(self) -> "KlingV4VideoGenRequest":
        validate_frame_inputs(self.image_url, self.image_last_url)
        return self


class Wan27VideoGenRequest(_StrictVideoPayload):
    prompt: str = Field(min_length=1, max_length=5000)
    model: Literal["wan2.7"] = "wan2.7"
    duration: int = Field(default=5, ge=2, le=15)
    resolution: Wan27VideoResolution = "720p"
    aspect_ratio: Wan27VideoAspectRatio = "16:9"
    image_url: str | None = None
    image_last_url: str | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=5)
    reference_video_urls: list[str] = Field(default_factory=list, max_length=3)
    seed: int = Field(default=-1, ge=-1, le=2_147_483_647)
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "Wan27VideoGenRequest":
        for value in (self.image_url, self.image_last_url):
            if value is not None and not value.startswith(
                ("http://", "https://", "data:image/")
            ):
                raise ValueError(
                    "Wan 2.7 frame input must be an HTTP(S) URL or image data URI"
                )
        for value in self.reference_image_urls:
            if not value.startswith(("http://", "https://", "data:image/")):
                raise ValueError(
                    "Wan 2.7 reference image must be an HTTP(S) URL or image data URI"
                )
        for value in self.reference_video_urls:
            if not value.startswith(
                ("http://", "https://", "data:video/mp4;", "data:video/quicktime;")
            ):
                raise ValueError(
                    "Wan 2.7 reference video must be an HTTP(S) URL or MP4/MOV data URI"
                )
        if self.image_last_url and not self.image_url:
            raise ValueError("image_last_url requires image_url")
        if (self.image_url or self.image_last_url) and (
            self.reference_image_urls or self.reference_video_urls
        ):
            raise ValueError(
                "Wan 2.7 frame inputs cannot be combined with reference inputs"
            )
        reference_count = len(self.reference_image_urls) + len(
            self.reference_video_urls
        )
        if reference_count > 5:
            raise ValueError(
                "Wan 2.7 supports at most 5 reference images and videos in total"
            )
        if self.reference_video_urls and self.duration > 10:
            raise ValueError(
                "Wan 2.7 requests with reference videos support up to 10 seconds"
            )
        return self


def validate_frame_inputs(image: str | None, last_image: str | None) -> None:
    for value in (image, last_image):
        if value is not None and not value.startswith(
            ("http://", "https://", "data:image/")
        ):
            raise ValueError("Frame input must be an HTTP(S) URL or image data URI")
    if last_image and not image:
        raise ValueError("image_last_url requires image_url")


def validate_reference_inputs(images: list[str], videos: list[str]) -> None:
    for value in images:
        validate_frame_inputs(value, None)
    for value in videos:
        validate_provider_video(value)


def validate_provider_video(value: str) -> str:
    if not value.startswith(
        ("http://", "https://", "data:video/mp4;", "data:video/quicktime;")
    ):
        raise ValueError("Video input must be an HTTP(S) URL or MP4/MOV data URI")
    return value


def validate_audio_reference(value: str) -> str:
    if value.startswith("data:video/"):
        raise ValueError("Audio references must be HTTP(S) URLs or audio data URIs")
    return validate_tts_media(value)


class Wan30VideoGenRequest(_StrictVideoPayload):
    prompt: str = Field(min_length=1, max_length=20_000)
    model: Literal["wan3.0"] = "wan3.0"
    duration: int = Field(default=5, ge=2, le=30)
    resolution: Literal["480p", "720p", "1080p"] = "1080p"
    aspect_ratio: Literal["adaptive", Wan27VideoAspectRatio] = "adaptive"
    image_url: str | None = None
    image_last_url: str | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=10)
    reference_video_urls: list[str] = Field(default_factory=list, max_length=5)
    generate_audio: bool = True
    seed: int = Field(default=-1, ge=-1, le=2_147_483_647)
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "Wan30VideoGenRequest":
        validate_frame_inputs(self.image_url, self.image_last_url)
        validate_reference_inputs(self.reference_image_urls, self.reference_video_urls)
        if (self.image_url or self.image_last_url) and (
            self.reference_image_urls or self.reference_video_urls
        ):
            raise ValueError("Wan 3.0 frame inputs cannot be combined with references")
        return self


class HappyWanVideoGenRequest(_StrictVideoPayload):
    model: Literal["happywan"]
    prompt: str | None = Field(default=None, min_length=1, max_length=25_000)
    duration: int = Field(default=5, strict=True, ge=2, le=45)
    resolution: Literal["480p", "720p", "1080p"] = "1080p"
    aspect_ratio: Literal["adaptive", "21:9", Wan27VideoAspectRatio] = "adaptive"
    image_url: str | None = None
    image_last_url: str | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=50)
    reference_video_urls: list[str] = Field(default_factory=list, max_length=10)
    reference_audio_urls: list[str] = Field(default_factory=list, max_length=10)
    generate_audio: bool = True
    callback_url: HttpUrl | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "HappyWanVideoGenRequest":
        frames = self.image_url or self.image_last_url
        references = (
            self.reference_image_urls
            or self.reference_video_urls
            or self.reference_audio_urls
        )
        if frames and references:
            raise ValueError("HappyWan frame inputs cannot be combined with references")
        if self.prompt is not None and not self.prompt.strip():
            raise ValueError("prompt must not be blank")
        if self.prompt is None and not (frames or references):
            raise ValueError("HappyWan requires a prompt or media")
        validate_frame_inputs(self.image_url, None)
        validate_frame_inputs(self.image_last_url, None)
        validate_reference_inputs(self.reference_image_urls, self.reference_video_urls)
        for value in self.reference_audio_urls:
            validate_audio_reference(value)
        return self


class PixVerseVideoGenRequest(_StrictVideoPayload):
    model: Literal["pixverse-v7"]
    prompt: str = ""
    duration: int = Field(default=5, strict=True, ge=3, le=60)
    resolution: Literal["480p", "720p", "1080p", "2k"] = "720p"
    aspect_ratio: Literal[
        "16:9", "9:16", "4:3", "3:4", "1:1", "2:3", "3:2", "21:9", "auto"
    ] = "16:9"
    seed: int = Field(default=0, ge=0, le=2_147_483_647)
    image_url: str | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=30)
    reference_video_urls: list[str] = Field(default_factory=list, max_length=5)
    reference_audio_urls: list[str] = Field(default_factory=list, max_length=5)
    generate_audio: bool = True
    callback_url: HttpUrl | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "PixVerseVideoGenRequest":
        visual = self.reference_image_urls or self.reference_video_urls
        if self.image_url and (visual or self.reference_audio_urls):
            raise ValueError("PixVerse accepts a single first frame or references")
        if not self.prompt.strip() and (
            visual or not (self.image_url or self.reference_audio_urls)
        ):
            raise ValueError("A prompt is required for text or visual references")
        if self.aspect_ratio == "auto" and not visual:
            raise ValueError("auto requires reference images or videos")
        validate_frame_inputs(self.image_url, None)
        validate_reference_inputs(self.reference_image_urls, self.reference_video_urls)
        for value in self.reference_audio_urls:
            validate_audio_reference(value)
        return self


class Flux3VideoGenRequest(_StrictVideoPayload):
    prompt: str = Field(min_length=1, max_length=5000)
    model: Literal["flux3"] = "flux3"
    duration: int = Field(default=5, ge=5, le=20)
    resolution: Literal["720p", "1080p"] = "720p"
    aspect_ratio: Flux3VideoAspectRatio = "16:9"
    image_url: str | None = None
    image_last_url: str | None = None
    generate_audio: bool = True
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_frames(self) -> "Flux3VideoGenRequest":
        validate_frame_inputs(self.image_url, self.image_last_url)
        return self


class VideoEditSourcePayload(_StrictVideoPayload):
    video_url: Annotated[str, AfterValidator(validate_provider_video)] | None = None
    video_from_task_id: UUID | None = None

    @model_validator(mode="after")
    def validate_video_source(self) -> "VideoEditSourcePayload":
        embedded = sum(
            item.get("type") == "video_url" for item in getattr(self, "content", [])
        )
        sources = embedded + bool(self.video_url) + bool(self.video_from_task_id)
        if sources > 1:
            raise ValueError(
                "Provide only one video source: "
                "video_url, video_from_task_id, or content"
            )
        if not sources and getattr(self, "model", None) in {
            "wan2.7",
            "aleph2",
            "flux3",
            "flux3.1",
            "kling-4",
        }:
            raise ValueError("Either video_url or video_from_task_id must be provided")
        return self


class OmniVideoEditPayload(_StrictVideoPayload):
    prompt: str = Field(min_length=1)
    model: Literal["gemini-omni-1.2-flash"] = "gemini-omni-1.2-flash"
    video_from_task_id: UUID
    resolution: OmniVideoResolution = "720p"
    callback_url: HttpUrl | None = None


class Flux3VideoEditPayload(VideoEditSourcePayload):
    """Continue a source video using FLUX.3."""

    prompt: str = Field(min_length=1, max_length=5000)
    model: Literal["flux3"] = "flux3"
    duration: int = Field(default=5, ge=5, le=15)
    resolution: Literal["720p", "1080p"] = "720p"
    aspect_ratio: Flux3VideoAspectRatio = "16:9"
    generate_audio: bool = True
    callback_url: str | None = None


class _Flux31VideoSettings(_StrictVideoPayload):
    model: Literal["flux3.1"]
    prompt: str = Field(min_length=1, max_length=5000)
    quality: Flux31Quality = "high"
    resolution: Literal["720p", "1080p", "2k", "4k"] = "720p"
    aspect_ratio: Flux31VideoAspectRatio = "16:9"
    callback_url: HttpUrl | None = None
    reference_image_urls: list[str] = Field(default_factory=list, max_length=8)
    reference_video_urls: list[str] = Field(default_factory=list, max_length=8)
    reference_audio_urls: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_references(self) -> "_Flux31VideoSettings":
        validate_reference_inputs(self.reference_image_urls, self.reference_video_urls)
        for value in self.reference_audio_urls:
            validate_audio_reference(value)
        return self

    def reference_count(self) -> int:
        return (
            len(self.reference_image_urls)
            + len(self.reference_video_urls)
            + len(self.reference_audio_urls)
        )


class Flux31VideoGenRequest(_Flux31VideoSettings):
    duration: int = Field(default=5, ge=5, le=20, strict=True)
    image_url: str | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "Flux31VideoGenRequest":
        validate_frame_inputs(self.image_url, None)
        if self.reference_count() > 8:
            raise ValueError("FLUX 3.1 supports at most eight references in total")
        if self.image_url and self.reference_count():
            raise ValueError("The opening frame cannot be combined with references")
        return self


class Flux31VideoEditPayload(_Flux31VideoSettings, VideoEditSourcePayload):
    duration: int = Field(ge=5, le=20, strict=True)

    @model_validator(mode="after")
    def validate_reference_count(self) -> "Flux31VideoEditPayload":
        if self.reference_count() > 7:
            raise ValueError(
                "FLUX 3.1 supports at most seven additional references when editing"
            )
        return self


VideoGenerateRequest = Annotated[
    MiniMaxH3VideoGenRequest
    | LTX23VideoGenRequest
    | GrokVideoGenRequest
    | Grok15VideoGenRequest
    | OmniVideoGenRequest
    | Seedance2VideoGenRequest
    | KlingV3VideoGenRequest
    | KlingV3TurboVideoGenRequest
    | KlingV3OmniVideoGenRequest
    | KlingV4VideoGenRequest
    | Wan27VideoGenRequest
    | Wan30VideoGenRequest
    | HappyWanVideoGenRequest
    | PixVerseVideoGenRequest
    | Flux3VideoGenRequest
    | Flux31VideoGenRequest,
    Discriminator("model"),
    BeforeValidator(normalize_grok_model),
]


class VideoEditPayload(VideoEditSourcePayload, Seedance2BaseVideoRequest):
    """JSON request body for Seedance ``video_edit`` operations."""

    content: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_content(self) -> "VideoEditPayload":
        """Mirror the documented structural validation before making a request."""

        if self.draft_from_task_id:
            return self
        video_count = 0
        has_visual = bool(self.video_url or self.video_from_task_id)
        has_audio = False
        for item in self.content:
            item_type = item.get("type")
            if item_type == "text":
                if not isinstance(item.get("text"), str) or not item["text"]:
                    raise ValueError("text content item requires text")
                continue
            if item_type not in {"image_url", "video_url", "audio_url"}:
                raise ValueError("content item type is not supported")
            field = item_type
            media = item.get(field)
            if not isinstance(media, dict) or not isinstance(media.get("url"), str):
                raise ValueError(f"{field} content item requires a URL")
            url = media["url"]
            expected_role = f"reference_{item_type.removesuffix('_url')}"
            if item.get("role") != expected_role:
                raise ValueError(f"{field} content item has an invalid role")
            if item_type == "image_url" and not url.startswith(
                ("http://", "https://", "data:image/")
            ):
                raise ValueError("image_url must be an HTTP(S) URL or image data URI")
            if item_type == "video_url":
                if not url.startswith(
                    ("http://", "https://", "data:video/mp4;", "data:video/quicktime;")
                ):
                    raise ValueError(
                        "video_url must be an HTTP(S) URL or MP4/MOV data URI"
                    )
                video_count += 1
                has_visual = True
            if item_type == "audio_url":
                if not url.startswith(("http://", "https://", "data:audio/")):
                    raise ValueError(
                        "audio_url must be an HTTP(S) URL or audio data URI"
                    )
                has_audio = True
            if item_type == "image_url":
                has_visual = True
        if video_count > 1:
            raise ValueError("content supports at most one video_url item")
        if not has_visual and not has_audio:
            raise ValueError(
                "video_edit requires at least one image_url, video_url, "
                "or audio_url item"
            )
        if has_audio and not has_visual and self.model != "seedance2.5":
            raise ValueError(
                "audio_url requires at least one image_url or video_url item"
            )
        return self


class KlingV3OmniVideoEditPayload(VideoEditSourcePayload):
    """JSON request body for Kling 3 Omni video-to-video editing."""

    prompt: str
    model: Literal["kling-3-omni"] = "kling-3-omni"
    duration: int = Field(default=5, ge=3, le=10)
    resolution: Literal["720p", "1080p", "4k"] = "1080p"
    aspect_ratio: CommonVideoAspectRatio = "16:9"
    generate_audio: Literal[False] = False
    callback_url: str | None = None
    content: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_content(self) -> "KlingV3OmniVideoEditPayload":
        """Require the provider's single video reference and content shapes."""

        video_count = 0
        for item in self.content:
            item_type = item.get("type")
            if item_type == "text":
                if not isinstance(item.get("text"), str) or not item["text"]:
                    raise ValueError("text content item requires text")
                continue
            if item_type not in {"image_url", "video_url"}:
                raise ValueError("content item type is not supported")
            media = item.get(item_type)
            if not isinstance(media, dict) or not isinstance(media.get("url"), str):
                raise ValueError(f"{item_type} content item requires a URL")
            url = media["url"]
            if item_type == "image_url" and not url.startswith(
                ("http://", "https://", "data:image/")
            ):
                raise ValueError("image_url must be an HTTP(S) URL or image data URI")
            if item_type == "video_url":
                if not url.startswith(
                    ("http://", "https://", "data:video/mp4;", "data:video/quicktime;")
                ):
                    raise ValueError(
                        "video_url must be an HTTP(S) URL or MP4/MOV data URI"
                    )
                video_count += 1
        if video_count + bool(self.video_url or self.video_from_task_id) != 1:
            raise ValueError(
                "kling-3-omni video edit requires exactly one video reference"
            )
        if self.resolution == "4k":
            raise ValueError(
                "kling-3-omni video edit does not support 4k with video input"
            )
        return self


class KlingV4VideoEditPayload(VideoEditSourcePayload, _KlingV4VideoRequest):
    reference_image_urls: list[str] = Field(default_factory=list)

    @field_validator("reference_image_urls")
    @classmethod
    def validate_reference_images(cls, values: list[str]) -> list[str]:
        validate_reference_inputs(values, [])
        return values


class Wan27VideoEditPayload(VideoEditSourcePayload):
    """JSON request body for Wan 2.7 video editing."""

    prompt: str = Field(min_length=1, max_length=5000)
    model: Literal["wan2.7"] = "wan2.7"
    duration: int = Field(default=5, ge=2, le=10)
    resolution: Wan27VideoResolution = "720p"
    aspect_ratio: Wan27VideoAspectRatio = "16:9"
    reference_image_urls: list[str] = Field(default_factory=list, max_length=3)
    seed: int = Field(default=-1, ge=-1, le=2_147_483_647)
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_media(self) -> "Wan27VideoEditPayload":
        for value in self.reference_image_urls:
            if not value.startswith(("http://", "https://", "data:image/")):
                raise ValueError(
                    "Wan 2.7 reference image must be an HTTP(S) URL or image data URI"
                )
        return self


class Aleph2KeyframeRange(BaseModel):
    start_seconds: int = Field(ge=0)
    end_seconds: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_range(self) -> "Aleph2KeyframeRange":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class Aleph2Keyframe(BaseModel):
    image_url: str
    seconds: float | None = Field(default=None, ge=0, le=30)
    at: float | None = Field(default=None, ge=0, le=1)
    range: Aleph2KeyframeRange | None = None

    @model_validator(mode="after")
    def validate_keyframe(self) -> "Aleph2Keyframe":
        if not self.image_url.startswith(("https://", "data:image/")):
            raise ValueError(
                "Aleph 2 keyframe image_url must use HTTPS or an image data URI"
            )
        if len(self.image_url) > 2048 and not self.image_url.startswith("data:"):
            raise ValueError("Aleph 2 keyframe image_url exceeds 2048 characters")
        if (self.seconds is None) == (self.at is None):
            raise ValueError("Aleph 2 keyframe requires exactly one of seconds or at")
        return self


class Aleph2VideoEditPayload(VideoEditSourcePayload):
    model: Literal["aleph2"] = "aleph2"
    prompt: str | None = Field(default=None, min_length=1)
    keyframes: list[Aleph2Keyframe] = Field(default_factory=list, max_length=5)
    seed: int = Field(default=-1, ge=-1, le=4_294_967_295)
    target_aspect_ratio: Aleph2AspectRatio | None = None
    public_figure_threshold: PublicFigureThreshold | None = None
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_request(self) -> "Aleph2VideoEditPayload":
        if self.prompt is not None:
            code_units = len(self.prompt.encode("utf-16-le")) // 2
            if code_units > 1000:
                raise ValueError(
                    "Aleph 2 prompt must not exceed 1000 UTF-16 code units"
                )
        ranged = [keyframe.range is not None for keyframe in self.keyframes]
        if ranged and any(ranged) and not all(ranged):
            raise ValueError("All Aleph 2 keyframes must either set range or omit it")
        return self


VideoEditRequest = Annotated[
    VideoEditPayload
    | KlingV3OmniVideoEditPayload
    | KlingV4VideoEditPayload
    | Wan27VideoEditPayload
    | Aleph2VideoEditPayload
    | Flux3VideoEditPayload
    | Flux31VideoEditPayload
    | OmniVideoEditPayload,
    Discriminator("model"),
]


class VideoSoundtrackPayload(BaseModel):
    model: Literal["mmaudio", "mirelo-sfx"] = "mmaudio"
    video_url: str
    prompt: str = Field(default="", max_length=2000)
    seed: int = -1
    callback_url: HttpUrl | None = None

    @model_validator(mode="after")
    def validate_seed(self) -> "VideoSoundtrackPayload":
        if self.model == "mirelo-sfx" and not -1 <= self.seed <= 0xFFFFFFFF:
            raise ValueError("mirelo-sfx seed must be -1 or between 0 and 4294967295")
        return self


class ImageUpscalePayload(BaseModel):
    """Payload for image upscale from URL or another task result."""

    image_url: str | None = None
    image_from_task_id: str | None = None
    model: str = "seedvr2"
    callback_url: str | None = None

    @model_validator(mode="after")
    def validate_source(self) -> "ImageUpscalePayload":
        """Require exactly one source: --image or --task-id."""

        if bool(self.image_url) == bool(self.image_from_task_id):
            raise ValueError("Provide exactly one of --image or --task-id")
        return self


VideoUpscaleResolution = Literal["720p", "1080p", "1440p", "4k"]
VideoUpscaleModel = Literal["seedvr2", "topaz-prob-4", "topaz-slp-2.5", "topaz-ast-2"]
LipsyncVideoResolution = Literal["360p", "480p", "720p"]
LipsyncImageModel = Literal[
    "inftalk",
    "ltx23",
    "minimax-h3-turbo",
    "heygen-avatar-4",
    "heygen-avatar-6",
    "heygen-avatar-6-turbo",
]
LipsyncVideoModel = Literal["inftalk", "heygen-speed", "heygen-precision"]
LipsyncImageResolution = Literal["360p", "480p", "720p"]


class VideoUpscalePayload(BaseModel):
    """Payload for video upscale from URL or another task result."""

    video_url: str | None = None
    video_from_task_id: str | None = None
    model: VideoUpscaleModel = "seedvr2"
    callback_url: str | None = None
    resolution: VideoUpscaleResolution = Field(
        default="1080p",
        description=(
            "Output resolution; SeedVR2 source limits: "
            "20s at 1080p, 10s at 1440p, inclusive."
        ),
    )

    @model_validator(mode="after")
    def validate_source(self) -> "VideoUpscalePayload":
        """Require exactly one source: --video or --task-id."""

        if bool(self.video_url) == bool(self.video_from_task_id):
            raise ValueError("Provide exactly one of --video or --task-id")
        if self.model == "seedvr2" and self.resolution == "4k":
            raise ValueError("seedvr2 video_upscale supports resolution up to 1440p")
        return self


class LipsyncVideoPayload(BaseModel):
    """Payload for lipsync from source video and audio."""

    video_url: str
    audio_url: str
    model: LipsyncVideoModel = "inftalk"
    resolution: LipsyncVideoResolution = "480p"
    prompt: str | None = None
    seed: int = -1
    callback_url: str | None = None


class LipsyncImagePayload(BaseModel):
    """Payload for lipsync from a still image and audio."""

    model_config = ConfigDict(extra="forbid")

    image_url: str
    audio_url: str
    model: Literal["inftalk", "ltx23"] = "inftalk"
    resolution: LipsyncImageResolution = "480p"
    prompt: str | None = None
    seed: int = -1
    callback_url: str | None = None


class MiniMaxH3TurboImageLipsyncPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["minimax-h3-turbo"]
    image_url: str
    audio_url: str
    resolution: Literal["720p"] = "720p"
    prompt: str | None = None
    seed: int = -1
    callback_url: HttpUrl | None = None

    @field_validator("image_url")
    @classmethod
    def validate_image(cls, value: str) -> str:
        validate_frame_inputs(value, None)
        return value

    @field_validator("audio_url")
    @classmethod
    def validate_audio(cls, value: str) -> str:
        return validate_tts_media(value)


class HeyGenImageLipsyncPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["heygen-avatar-4"]
    image_url: str
    audio_url: str | None = None
    text: str | None = Field(default=None, min_length=1, max_length=10000)
    voice_id: str | None = Field(default=None, min_length=1)
    resolution: Literal["720p", "1080p"] = "1080p"
    aspect_ratio: Literal["auto", "16:9", "9:16", "4:5", "5:4", "1:1"] = "auto"
    prompt: str | None = None
    expressiveness: Literal["low", "medium", "high"] = "low"
    callback_url: HttpUrl | None = None

    @model_validator(mode="after")
    def validate_speech(self) -> "HeyGenImageLipsyncPayload":
        validate_frame_inputs(self.image_url, None)
        if self.audio_url is not None:
            validate_tts_media(self.audio_url)
            if self.text is not None or self.voice_id is not None:
                raise ValueError("audio_url cannot be combined with text or voice_id")
        elif (
            not self.text
            or not self.text.strip()
            or not self.voice_id
            or not self.voice_id.strip()
        ):
            raise ValueError("Provide audio_url or text with voice_id")
        return self


class HeyGenAvatar6Payload(BaseModel):
    """Avatar 6 animates a photo using supplied audio and motion controls."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["heygen-avatar-6", "heygen-avatar-6-turbo"]
    image_url: str
    audio_url: str
    resolution: Literal["1080p", "2k"] = "1080p"
    prompt: str | None = Field(default=None, min_length=1, max_length=1200)
    motion_expressiveness: Literal["default", "less"] = "default"
    callback_url: HttpUrl | None = None

    @field_validator("image_url")
    @classmethod
    def validate_image(cls, value: str) -> str:
        validate_frame_inputs(value, None)
        return value

    @field_validator("audio_url")
    @classmethod
    def validate_audio(cls, value: str) -> str:
        return validate_tts_media(value)


class VideoTranslatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_url: str
    output_language: str = Field(min_length=1, max_length=100)
    model: Literal["heygen-speed", "heygen-precision"] = "heygen-speed"
    callback_url: HttpUrl | None = None

    @field_validator("video_url")
    @classmethod
    def validate_video(cls, value: str) -> str:
        return validate_tts_media(value)

    @field_validator("output_language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("output_language cannot be empty")
        return value.strip()


class HeyGenVoicesPayload(BaseModel):
    language: str | None = None
    limit: int = Field(default=20, ge=1, le=100)
    token: str | None = None


TTSSpeaker = Literal[
    "Aiden",
    "Dylan",
    "Eric",
    "Ono_Anna",
    "Ryan",
    "Serena",
    "Sohee",
    "Uncle_Fu",
    "Vivian",
]


TTSStyle = Literal[
    "Auto",
    "Warm",
    "Gentle",
    "Calm",
    "Cheerful",
    "Friendly",
    "Serious",
    "Sad",
    "Angry",
    "Excited",
    "Soft",
    "Deep",
    "Clear",
    "Emotional",
    "Dramatic",
    "Whisper",
    "Breathy",
    "Husky",
    "Authoritative",
    "Storytelling",
    "News Anchor",
    "Documentary",
    "Customer Support",
    "Teacher",
    "Audiobook",
    "Energetic",
    "Relaxed",
    "Playful",
    "Mysterious",
    "Romantic",
    "Inspirational",
    "Formal",
    "Casual",
    "ASMR",
    "Noir",
    "Cinematic",
    "Trailer",
    "Motivational",
    "Robotic",
    "Vintage Radio",
    "Lullaby",
    "Comedy",
    "Interview",
    "Poetic",
    "Philosophical",
    "Sportscaster",
    "Meditation",
]


TTSCharacter = Literal[
    "Auto",
    "Female",
    "Male",
    "Young Female",
    "Young Male",
    "Girl",
    "Boy",
    "Child",
    "Teen",
    "Adult",
    "Senior Female",
    "Senior Male",
    "Narrator",
    "Announcer",
]


TTSLanguage = Literal[
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "French",
    "German",
    "Spanish",
    "Portuguese",
    "Russian",
    "Italian",
]


TTSCreateModel = Literal[
    "qwen3",
    "eleven_v4",
    "eleven_v4_turbo",
    "eleven_v3",
    "eleven_v3_conversational",
    "eleven_multilingual_v2",
    "eleven_flash_v2_5",
]
TTSDesignModel = Literal["qwen3", "eleven_multilingual_ttv_v2", "eleven_ttv_v3"]
TTSProvider = Literal["labs", "elevenlabs"]


class _TTSPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    callback_url: HttpUrl | None = None


class _QwenTTSPayload(_TTSPayload):
    text: str = Field(min_length=1, max_length=200)
    language: TTSLanguage = "Auto"
    seed: int = -1

    @field_validator(
        "language", "speaker", "style", "character", mode="before", check_fields=False
    )
    @classmethod
    def normalize_enum(cls, value: Any, info: Any) -> Any:
        choices = {
            "language": TTSLanguage,
            "speaker": TTSSpeaker,
            "style": TTSStyle,
            "character": TTSCharacter,
        }
        for choice in get_args(choices[info.field_name]):
            if str(value).lower() in {choice.lower(), choice.lower().replace(" ", "_")}:
                return choice
        return value


class TTSDefaultCreatePayload(_TTSPayload):
    """Validate shared inputs while the API chooses the model and its defaults."""

    text: str = Field(min_length=1)
    voice_id: UUID | None = None
    speaker: str | None = None
    style: str | None = None
    language: str | None = None
    prompt: str | None = None
    seed: int | None = None


class QwenTTSCreatePayload(_QwenTTSPayload):
    model: Literal["qwen3"] = "qwen3"
    speaker: TTSSpeaker = "Ryan"
    style: TTSStyle = "Auto"
    prompt: str = Field(default="", max_length=1000)


class ElevenLabsTTSCreatePayload(_TTSPayload):
    model: Literal[
        "eleven_v4",
        "eleven_v4_turbo",
        "eleven_v3",
        "eleven_v3_conversational",
        "eleven_multilingual_v2",
        "eleven_flash_v2_5",
    ]
    text: str = Field(min_length=1, max_length=2048)
    voice_id: UUID


def validate_tts_media(value: str) -> str:
    if value.startswith(("http://", "https://")):
        return value
    if re.fullmatch(
        r"data:(audio|video)/[a-zA-Z0-9.+\-]+;base64,[A-Za-z0-9+/]+=*", value
    ):
        return value
    raise ValueError("Audio must be an HTTP(S) URL or a base64 media data URI")


class TTSClonePayload(_QwenTTSPayload):
    model: Literal["qwen3"]
    audio_url: str | None = None
    voice_id: UUID | None = None

    @field_validator("audio_url")
    @classmethod
    def validate_audio(cls, value: str | None) -> str | None:
        return validate_tts_media(value) if value is not None else None

    @model_validator(mode="after")
    def validate_reference(self) -> "TTSClonePayload":
        if (self.audio_url is None) == (self.voice_id is None):
            raise ValueError("Provide exactly one of --audio or --voice-id")
        return self


class QwenTTSDesignPayload(_QwenTTSPayload):
    model: Literal["qwen3"]
    character: TTSCharacter = "Female"
    style: TTSStyle = "Auto"
    prompt: str = Field(default="", max_length=1000)


class ElevenLabsTTSDesignPayload(_TTSPayload):
    model: Literal["eleven_multilingual_ttv_v2", "eleven_ttv_v3"]
    text: str = Field(min_length=100, max_length=1000)
    prompt: str = Field(min_length=20, max_length=1000)


TTS_CREATE_PAYLOADS: dict[str, type[BaseModel]] = {
    "qwen3": QwenTTSCreatePayload,
    **dict.fromkeys(
        (
            "eleven_v4",
            "eleven_v4_turbo",
            "eleven_v3",
            "eleven_v3_conversational",
            "eleven_multilingual_v2",
            "eleven_flash_v2_5",
        ),
        ElevenLabsTTSCreatePayload,
    ),
}
TTS_DESIGN_PAYLOADS: dict[str, type[BaseModel]] = {
    "qwen3": QwenTTSDesignPayload,
    "eleven_multilingual_ttv_v2": ElevenLabsTTSDesignPayload,
    "eleven_ttv_v3": ElevenLabsTTSDesignPayload,
}


class TTSVoiceSavePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)
    provider: TTSProvider | None = "labs"
    audio_urls: list[str] | None = Field(default=None, min_length=1, max_length=10)
    preview_id: UUID | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Voice name cannot be blank")
        return value.strip()

    @field_validator("audio_urls")
    @classmethod
    def validate_samples(cls, value: list[str] | None) -> list[str] | None:
        if value is not None:
            for url in value:
                validate_tts_media(url)
                if not url.startswith("data:") and len(url) > 2048:
                    raise ValueError("Sample URL must contain at most 2048 characters")
        return value

    @model_validator(mode="after")
    def validate_source(self) -> "TTSVoiceSavePayload":
        if self.preview_id is not None:
            if (
                self.provider is not None and "provider" in self.model_fields_set
            ) or self.audio_urls is not None:
                raise ValueError("Provide --preview-id without --provider or --audio")
            self.provider = None
        elif self.provider is None or self.audio_urls is None:
            raise ValueError("Provide --preview-id or audio samples")
        elif self.provider == "labs" and len(self.audio_urls) != 1:
            raise ValueError("Qwen requires exactly one audio reference")
        return self


class TTSVoicesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: TTSProvider = "labs"
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=50, ge=1, le=100)


class TTSVoiceDeletePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    voice_id: UUID
