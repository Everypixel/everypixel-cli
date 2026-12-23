"""Everypixel CLI Typer application.

This module defines the command tree and runtime option resolution.
HTTP logic lives in client.py; Pydantic payload validation lives in schemas.py.
"""

from __future__ import annotations

import sys
import traceback
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, NoReturn, Optional

import typer
from click import BadParameter, ClickException
from typer.core import TyperGroup

try:  # Typer 0.26+ vendors Click while older supported releases import it.
    from typer._click.exceptions import ClickException as TyperClickException
except ImportError:  # pragma: no cover - exercised with older Typer versions.
    TyperClickException = ClickException  # type: ignore[misc, assignment]

from .application import ApplicationServices, ExecutionOptions
from .application.serialization import serialize_operation_result
from .application.services import parse_generic_payload
from .client import APIClient
from .config import (
    DEFAULT_BASE_URL,
    ProfileConfig,
    delete_credentials,
    load_config,
    resolved_settings,
    safe_config_payload,
    save_config,
    save_credentials,
    set_config_value,
    use_profile,
)
from .errors import (
    CLIError,
    InternalCLIError,
    ValidationCLIError,
    mask_secret,
    normalize_exception,
)
from .openapi import load_schema
from .output import ChatRenderer, emit_error, emit_human, emit_json


def json_output_requested(args: Sequence[str]) -> bool:
    """Detect JSON mode before Click has parsed the full command line."""

    for index, argument in enumerate(args):
        if argument == "--":
            break
        if argument in {"--output-json", "-j", "--jq"}:
            return True
        if argument.startswith("--jq="):
            return True
        if (
            argument == "--output"
            and index + 1 < len(args)
            and args[index + 1] == "json"
        ):
            return True
        if argument == "--output=json":
            return True
    return False


class JSONErrorBoundaryGroup(TyperGroup):
    """Render Click parsing failures through the shared JSON error contract."""

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,
    ) -> Any:
        raw_args = list(args) if args is not None else sys.argv[1:]
        if not json_output_requested(raw_args):
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )

        try:
            result = super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=False,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        except (ClickException, TyperClickException) as exc:
            emit_error(
                ValidationCLIError(exc.format_message()),
                output_json=True,
            )
            if not standalone_mode:
                raise
            raise SystemExit(exc.exit_code) from exc

        if standalone_mode:
            raise SystemExit(result if isinstance(result, int) else 0)
        return result


app = typer.Typer(
    cls=JSONErrorBoundaryGroup,
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
auth_app = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(no_args_is_help=True)
profile_app = typer.Typer(no_args_is_help=True)
image_app = typer.Typer(no_args_is_help=True)
video_app = typer.Typer(no_args_is_help=True)
lipsync_app = typer.Typer(no_args_is_help=True)
audio_app = typer.Typer(no_args_is_help=True)
docs_app = typer.Typer(no_args_is_help=True)
schema_app = typer.Typer(no_args_is_help=True)
mcp_app = typer.Typer(no_args_is_help=True)

app.add_typer(auth_app, name="auth")
app.add_typer(config_app, name="config")
config_app.add_typer(profile_app, name="profile")
app.add_typer(image_app, name="image")
app.add_typer(video_app, name="video")
app.add_typer(lipsync_app, name="lipsync")
app.add_typer(audio_app, name="audio")
app.add_typer(docs_app, name="docs")
app.add_typer(schema_app, name="schema")
app.add_typer(mcp_app, name="mcp")


class OutputMode(str, Enum):
    human = "human"
    json = "json"


def positive_float(value: float) -> float:
    """Reject zero and negative wait controls at the CLI boundary."""

    if value <= 0:
        raise typer.BadParameter("must be greater than 0")
    return value


WaitOption = Annotated[
    Optional[bool], typer.Option("--wait/--no-wait", help="Override wait mode.")
]
EstimateCostOption = Annotated[
    bool,
    typer.Option("--estimate-cost", help="Estimate USD cost without creating a task."),
]
DraftOption = Annotated[
    Optional[bool],
    typer.Option("--draft/--no-draft", help="Seedance 2.5 preview at 480p."),
]
DraftFromTaskOption = Annotated[
    Optional[str],
    typer.Option("--draft-from-task-id", help="Render a Seedance 2.5 draft at 1080p."),
]
DownloadOption = Annotated[
    Optional[Path],
    typer.Option("--download", "-d", help="Download result URLs into a directory."),
]
OutputJsonOption = Annotated[
    bool, typer.Option("--output-json", "-j", help="Alias for --output json.")
]
JqOption = Annotated[
    Optional[str], typer.Option("--jq", help="Apply jq expression to JSON output.")
]


@dataclass
class Runtime:
    """Resolved settings for one CLI invocation."""

    base_url: str
    profile: str
    client_id: str | None
    client_secret: str | None
    output_json: bool
    jq: str | None
    wait: bool
    timeout: float
    poll_interval: float
    download: Path | None
    no_color: bool
    debug: bool
    estimate_cost: bool = False
    _services: ApplicationServices | None = field(
        default=None,
        init=False,
        repr=False,
    )

    def client(self) -> APIClient:
        """Create an API client with the current credentials."""

        return APIClient(
            base_url=self.base_url,
            client_id=self.client_id,
            client_secret=self.client_secret,
        )

    def services(self) -> ApplicationServices:
        """Create the CLI-independent operation services for this invocation."""

        if self._services is None:
            self._services = ApplicationServices.with_client(self.client())
        return self._services

    def close(self) -> None:
        """Close transport resources created for this invocation."""

        if self._services is not None:
            self._services.close()

    def execution_options(self, *, wait: bool | None = None) -> ExecutionOptions:
        """Build application execution options from the resolved CLI runtime."""

        return ExecutionOptions(
            wait=self.wait if wait is None else wait,
            estimate_cost=self.estimate_cost,
            download_directory=self.download,
            timeout=self.timeout,
            poll_interval=self.poll_interval,
        )


def get_runtime(ctx: typer.Context) -> Runtime:
    """Read Runtime from Typer context or fail with a CLI error."""

    if not isinstance(ctx.obj, Runtime):
        raise CLIError("Runtime context is not initialized")
    return ctx.obj


@app.callback()
def main(
    ctx: typer.Context,
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Override API base URL for this run."),
    ] = None,
    profile: Annotated[
        Optional[str], typer.Option("--profile", help="Config profile name.")
    ] = None,
    dev: Annotated[bool, typer.Option("--dev", help="Use the dev profile.")] = False,
    output: Annotated[
        OutputMode, typer.Option("--output", help="Output mode: human or json.")
    ] = OutputMode.human,
    output_json: Annotated[
        bool, typer.Option("--output-json", "-j", help="Alias for --output json.")
    ] = False,
    jq: Annotated[
        Optional[str], typer.Option("--jq", help="Apply jq expression to JSON output.")
    ] = None,
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="Wait for async task completion.")
    ] = True,
    timeout: Annotated[
        float,
        typer.Option(
            "--timeout",
            callback=positive_float,
            help="Task wait timeout in seconds.",
        ),
    ] = 1800.0,
    poll_interval: Annotated[
        float,
        typer.Option(
            "--poll-interval",
            callback=positive_float,
            help="Task polling interval in seconds.",
        ),
    ] = 2.0,
    download: Annotated[
        Optional[Path],
        typer.Option("--download", "-d", help="Download result URLs into a directory."),
    ] = None,
    no_color: Annotated[
        bool, typer.Option("--no-color", help="Disable colored human output.")
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            help="Include sanitized stack frames for unexpected internal errors.",
        ),
    ] = False,
) -> None:
    """Global callback that resolves settings shared by all commands."""

    try:
        settings = resolved_settings(profile=profile, dev=dev, base_url=base_url)
    except Exception as exc:
        error = error_with_debug_context(normalized_error(exc), exc, enabled=debug)
        emit_error(
            error,
            output_json=output_json or output == OutputMode.json or jq is not None,
            no_color=no_color,
        )
        raise typer.Exit(error.exit_code) from exc
    runtime = Runtime(
        base_url=settings["base_url"],
        profile=settings["profile"],
        client_id=settings["client_id"],
        client_secret=settings["client_secret"],
        output_json=output_json or output == OutputMode.json or jq is not None,
        jq=jq,
        wait=wait,
        timeout=timeout,
        poll_interval=poll_interval,
        download=download,
        no_color=no_color,
        debug=debug,
    )
    ctx.obj = runtime
    ctx.call_on_close(runtime.close)


def finish(ctx: typer.Context, payload: Any, *, title: str | None = None) -> None:
    """Print payload in the selected output format."""

    runtime = get_runtime(ctx)
    if hasattr(payload, "saved_files") and hasattr(payload, "value"):
        payload = serialize_operation_result(payload)
    if runtime.output_json:
        emit_json(payload, runtime.jq)
    else:
        emit_human(payload, title=title, no_color=runtime.no_color)


def normalized_error(exc: Exception) -> CLIError:
    """Convert expected technical exceptions to application errors."""

    if isinstance(exc, BadParameter):
        return ValidationCLIError(str(exc))
    return normalize_exception(exc)


def error_with_debug_context(
    error: CLIError,
    exc: Exception,
    *,
    enabled: bool,
) -> CLIError:
    """Attach stack locations without exception messages, locals, or payloads."""

    if not enabled or not isinstance(error, InternalCLIError):
        return error
    frames = traceback.extract_tb(exc.__traceback__)[-20:]
    return InternalCLIError(
        error.message,
        details={
            "exception_type": type(exc).__name__,
            "stack": [
                {
                    "file": sanitized_stack_filename(frame.filename),
                    "line": frame.lineno,
                    "function": frame.name,
                }
                for frame in frames
            ],
        },
    )


def sanitized_stack_filename(filename: str) -> str:
    """Keep project-relative locations while hiding host-specific path prefixes."""

    path = Path(filename)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except (OSError, ValueError):
        return path.name


def stop_with_error(ctx: typer.Context, exc: Exception) -> NoReturn:
    """Render one error through the sole CLI output boundary and exit."""

    runtime = ctx.obj if isinstance(ctx.obj, Runtime) else None
    error = error_with_debug_context(
        normalized_error(exc),
        exc,
        enabled=bool(runtime and runtime.debug),
    )
    emit_error(
        error,
        output_json=bool(runtime and runtime.output_json),
        no_color=bool(runtime and runtime.no_color),
    )
    raise typer.Exit(error.exit_code) from exc


def run_action(
    ctx: typer.Context,
    action: Callable[[], Any],
    *,
    render: Callable[[Any], None] | None = None,
) -> None:
    """Run a command action and handle all expected application errors."""

    try:
        value = action()
        if render is None:
            finish(ctx, value)
        else:
            render(value)
    except typer.Exit:
        raise
    except (
        Exception
    ) as exc:  # Boundary deliberately turns unexpected errors into clean CLI failures.
        stop_with_error(ctx, exc)


def apply_common_options(
    ctx: typer.Context,
    *,
    wait_option: bool | None = None,
    download: Path | None = None,
    output_json: bool = False,
    jq_expr: str | None = None,
    estimate_cost: bool = False,
) -> Runtime:
    """Apply command-local common flags on top of global runtime settings."""

    runtime = get_runtime(ctx)
    if estimate_cost:
        runtime.estimate_cost = True
    if output_json or jq_expr is not None:
        runtime.output_json = True
    if jq_expr is not None:
        runtime.jq = jq_expr
    if download is not None:
        runtime.download = download
    if wait_option is not None:
        runtime.wait = wait_option
    return runtime


@app.command("chat")
def chat(
    ctx: typer.Context,
    prompt: Annotated[
        Optional[str], typer.Argument(help="User message to append.")
    ] = None,
    system: Annotated[
        Optional[str], typer.Option("--system", help="System instruction.")
    ] = None,
    input_file: Annotated[
        Optional[Path],
        typer.Option(
            "--input-file",
            help="JSON request with messages, tools, and other chat options.",
        ),
    ] = None,
    model: Annotated[
        Optional[str], typer.Option("--model", help="Chat model (default: glm-5.3).")
    ] = None,
    stream: Annotated[
        Optional[bool],
        typer.Option("--stream/--no-stream", help="Stream the response."),
    ] = None,
    max_completion_tokens: Annotated[
        Optional[int], typer.Option("--max-completion-tokens")
    ] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature")] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p")] = None,
    reasoning_effort: Annotated[
        Optional[str], typer.Option("--reasoning-effort", help="low, high, or max.")
    ] = None,
    show_reasoning: Annotated[
        bool,
        typer.Option("--show-reasoning", help="Include reasoning in human output."),
    ] = False,
    request_timeout: Annotated[
        float,
        typer.Option(
            "--request-timeout",
            callback=positive_float,
            help="HTTP timeout in seconds.",
        ),
    ] = 240.0,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Chat with GLM-5.3 using a prompt or a JSON conversation."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    renderer = ChatRenderer(show_reasoning=show_reasoning, no_color=runtime.no_color)

    def render(result: Any) -> None:
        if runtime.output_json:
            finish(ctx, result)
        else:
            renderer.finish(serialize_operation_result(result))

    run_action(
        ctx,
        lambda: runtime.services().execute_chat(
            prompt=prompt,
            system=system,
            input_file=input_file,
            model=model,
            stream=stream,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            request_timeout=request_timeout,
            execution=runtime.execution_options(),
            on_chunk=None if runtime.output_json else renderer.chunk,
        ),
        render=render,
    )


@auth_app.command("configure")
def auth_configure(
    ctx: typer.Context,
    client_id: Annotated[str, typer.Option("--client-id", prompt=True)],
    client_secret: Annotated[
        str, typer.Option("--client-secret", prompt=True, hide_input=True)
    ],
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Persist base URL for the current profile."),
    ] = None,
) -> None:
    """Save Basic Auth credentials for the current profile."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        keyring_ok = save_credentials(runtime.profile, client_id, client_secret)
        if base_url:
            set_config_value(runtime.profile, "base_url", base_url)
        return {
            "profile": runtime.profile,
            "client_id": client_id,
            "base_url": base_url or runtime.base_url,
            "storage": "keyring" if keyring_ok else "config_file",
        }

    run_action(ctx, action)


@auth_app.command("check")
def auth_check(ctx: typer.Context) -> None:
    """Check that stored credentials are accepted by the API."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        payload = serialize_operation_result(runtime.services().check_auth())
        return {
            **payload,
            "profile": runtime.profile,
            "base_url": runtime.base_url,
        }

    run_action(ctx, action)


@auth_app.command("whoami")
def auth_whoami(ctx: typer.Context) -> None:
    """Show the active profile and masked credentials."""

    runtime = get_runtime(ctx)
    run_action(
        ctx,
        lambda: {
            "profile": runtime.profile,
            "base_url": runtime.base_url,
            "client_id": runtime.client_id,
            "client_secret": mask_secret(runtime.client_secret),
        },
    )


@auth_app.command("logout")
def auth_logout(ctx: typer.Context) -> None:
    """Remove credentials from the current profile."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        delete_credentials(runtime.profile)
        return {"status": "ok", "profile": runtime.profile}

    run_action(ctx, action)


@config_app.command("set")
def config_set(ctx: typer.Context, key: str, value: str) -> None:
    """Set a supported option for the current profile."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        set_config_value(runtime.profile, key, value)
        return {"status": "ok", "profile": runtime.profile, key: value}

    run_action(ctx, action)


@config_app.command("get")
def config_get(ctx: typer.Context, key: str) -> None:
    """Show a setting from the current profile."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        if key != "base_url":
            raise ValidationCLIError("Only base_url is supported")
        return {"profile": runtime.profile, key: runtime.base_url}

    run_action(ctx, action)


@config_app.command("list")
def config_list(ctx: typer.Context) -> None:
    """Show local configuration without exposing secrets."""

    run_action(ctx, lambda: safe_config_payload(load_config()))


@profile_app.command("create")
def profile_create(
    ctx: typer.Context,
    name: str,
    base_url: Annotated[str, typer.Option("--base-url")] = DEFAULT_BASE_URL,
) -> None:
    run_action(ctx, lambda: create_profile_payload(name, base_url))


def create_profile_payload(name: str, base_url: str) -> dict[str, Any]:
    """Create or update a profile and return a result payload."""

    config = load_config()
    config.profiles[name] = config.profiles.get(name) or ProfileConfig()
    config.profiles[name].base_url = base_url
    save_config(config)
    return {"status": "ok", "profile": name, "base_url": base_url}


@profile_app.command("use")
def profile_use(ctx: typer.Context, name: str) -> None:
    """Make a profile active for future runs."""

    def action() -> dict[str, Any]:
        use_profile(name)
        return {"status": "ok", "profile": name}

    run_action(ctx, action)


@image_app.command("generate")
def image_generate(
    ctx: typer.Context,
    prompt: str,
    model: Annotated[str, typer.Option("--model")] = "krea2",
    size: Annotated[Optional[str], typer.Option("--size")] = None,
    style: Annotated[Optional[str], typer.Option("--style")] = None,
    image: Annotated[Optional[str], typer.Option("--image")] = None,
    lora_url: Annotated[Optional[str], typer.Option("--lora-url")] = None,
    controls: Annotated[
        Optional[str],
        typer.Option("--controls", help="Recraft palette controls as JSON."),
    ] = None,
    resolution: Annotated[Optional[str], typer.Option("--resolution")] = None,
    quality: Annotated[
        Optional[str],
        typer.Option(
            "--quality",
            help=(
                "Krea 2: low or medium. GPT Image: low, medium, high "
                "(2.5/2.6 also xhigh, max). FLUX 3.1: fast or high."
            ),
        ),
    ] = None,
    complexity: Annotated[
        Optional[str], typer.Option(help="GPT Image 2.6 planning complexity.")
    ] = None,
    output_format: Annotated[
        Optional[str], typer.Option(help="GPT Image 2.6 output format.")
    ] = None,
    output_compression: Optional[int] = None,
    frame_count: Optional[int] = None,
    frame_duration_ms: Optional[int] = None,
    seed: Annotated[int, typer.Option("--seed")] = -1,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Start image generation."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_image_generate(
            prompt=prompt,
            model=model,
            image_size=size,
            style=style,
            image=image,
            lora_url=lora_url,
            controls=controls,
            resolution=resolution,
            quality=quality,
            complexity=complexity,
            output_format=output_format,
            output_compression=output_compression,
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
            seed=seed,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@image_app.command("edit")
def image_edit(
    ctx: typer.Context,
    prompt: str,
    image: Annotated[
        list[str],
        typer.Option("--image", help="Image URL or local path. Can be repeated."),
    ],
    model: Annotated[str, typer.Option("--model")] = "flux2",
    size: Annotated[Optional[str], typer.Option("--size")] = None,
    resolution: Annotated[Optional[str], typer.Option("--resolution")] = None,
    megapixel_ratio: Annotated[
        Optional[float], typer.Option("--megapixel-ratio")
    ] = None,
    quality: Annotated[
        Optional[str],
        typer.Option(
            "--quality",
            help=(
                "GPT Image: low, medium, high (2.5/2.6 also xhigh, max). "
                "FLUX 3.1: fast or high."
            ),
        ),
    ] = None,
    complexity: Annotated[
        Optional[str], typer.Option(help="GPT Image 2.6 planning complexity.")
    ] = None,
    output_format: Annotated[
        Optional[str], typer.Option(help="GPT Image 2.6 output format.")
    ] = None,
    output_compression: Optional[int] = None,
    frame_count: Optional[int] = None,
    frame_duration_ms: Optional[int] = None,
    seed: Annotated[int, typer.Option("--seed")] = -1,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Start image editing."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_image_edit(
            prompt=prompt,
            images=image,
            model=model,
            image_size=size,
            resolution=resolution,
            megapixel_ratio=megapixel_ratio,
            quality=quality,
            complexity=complexity,
            output_format=output_format,
            output_compression=output_compression,
            frame_count=frame_count,
            frame_duration_ms=frame_duration_ms,
            seed=seed,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@image_app.command("vectorize")
def image_vectorize(
    ctx: typer.Context,
    image: Annotated[str, typer.Argument(help="Image URL or local path.")],
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Convert an image to SVG."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_image_vectorize(
            image=image,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@image_app.command("upscale")
def image_upscale(
    ctx: typer.Context,
    image: Annotated[Optional[str], typer.Option("--image")] = None,
    task_id: Annotated[Optional[str], typer.Option("--task-id")] = None,
    model: Annotated[str, typer.Option("--model")] = "seedvr2",
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Start image upscale from a URL/file or task_id."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_image_upscale(
            image=image,
            task_id=task_id,
            model=model,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@image_app.command("angles")
def image_angles(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    azimuth: str = "front",
    elevation: str = "eye_level",
    distance: str = "medium",
    prompt: Optional[str] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Change image angle through a dedicated endpoint."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_image_angles(
            image=image,
            azimuth=azimuth,
            elevation=elevation,
            distance=distance,
            prompt=prompt,
            execution=runtime.execution_options(),
        ),
    )


@image_app.command("colors")
def image_colors(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    reference: Annotated[str, typer.Option("--reference")],
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Transfer reference colors to the source image."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_image_colors(
            image=image,
            reference=reference,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("generate")
def video_generate(
    ctx: typer.Context,
    prompt: Annotated[
        Optional[str],
        typer.Argument(
            help="Optional for draft finalization or supported media inputs."
        ),
    ] = None,
    model: str = "ltx23",
    quality: Annotated[
        Optional[str], typer.Option(help="FLUX 3.1 quality: fast or high.")
    ] = None,
    duration: Optional[int] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Annotated[Optional[str], typer.Option("--aspect-ratio")] = None,
    image: Annotated[
        Optional[str], typer.Option("--image", help="First frame URL or local path.")
    ] = None,
    last_image: Annotated[
        Optional[str],
        typer.Option("--last-image", help="Last frame URL or local path."),
    ] = None,
    reference_image: Annotated[
        list[str],
        typer.Option(
            "--reference-image",
            help=("Reference image URL or local path. Can be repeated."),
        ),
    ] = [],
    reference_video: Annotated[
        list[str],
        typer.Option(
            "--reference-video",
            help="Reference video URL or local path. Can be repeated.",
        ),
    ] = [],
    reference_audio: Annotated[
        list[str],
        typer.Option(
            "--reference-audio",
            help="Reference audio URL or local path. Can be repeated.",
        ),
    ] = [],
    seed: Optional[int] = None,
    generate_audio: Annotated[
        Optional[bool], typer.Option("--generate-audio/--no-generate-audio")
    ] = None,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    draft: DraftOption = None,
    draft_from_task_id: DraftFromTaskOption = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Generate video from a prompt, frames, or references."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_video_generate(
            draft=draft,
            draft_from_task_id=draft_from_task_id,
            prompt=prompt,
            model=model,
            quality=quality,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            image=image,
            last_image=last_image,
            reference_images=reference_image,
            reference_videos=reference_video,
            reference_audios=reference_audio,
            seed=seed,
            generate_audio=generate_audio,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("edit")
def video_edit(
    ctx: typer.Context,
    prompt: Annotated[
        Optional[str],
        typer.Argument(help="Edit prompt; optional for Aleph 2 or draft finalization."),
    ] = None,
    model: Annotated[str, typer.Option("--model")] = "seedance2",
    quality: Annotated[
        Optional[str], typer.Option(help="FLUX 3.1 quality: fast or high.")
    ] = None,
    image: Annotated[
        list[str], typer.Option("--image", help="Reference image URL or local path.")
    ] = [],
    video: Annotated[
        Optional[str],
        typer.Option("--video", help="Reference video URL or local path."),
    ] = None,
    task_id: Annotated[
        Optional[str],
        typer.Option(
            "--task-id", help="Owned source video task ID; required for Omni."
        ),
    ] = None,
    audio: Annotated[
        Optional[str],
        typer.Option("--audio", help="Reference audio URL or local path."),
    ] = None,
    reference_video: Annotated[
        list[str], typer.Option(help="FLUX 3.1 reference video. Can be repeated.")
    ] = [],
    reference_audio: Annotated[
        list[str], typer.Option(help="FLUX 3.1 reference audio. Can be repeated.")
    ] = [],
    duration: Optional[int] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Annotated[Optional[str], typer.Option("--aspect-ratio")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed")] = None,
    keyframe: Annotated[
        list[str],
        typer.Option(
            "--keyframe",
            help=(
                "Aleph 2 keyframe JSON with image_url and seconds or at. "
                "Can be repeated."
            ),
        ),
    ] = [],
    public_figure_threshold: Annotated[
        Optional[str], typer.Option("--public-figure-threshold")
    ] = None,
    generate_audio: Annotated[
        Optional[bool], typer.Option("--generate-audio/--no-generate-audio")
    ] = None,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    draft: DraftOption = None,
    draft_from_task_id: DraftFromTaskOption = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Edit video using media or an owned source task."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_video_edit(
            draft=draft,
            draft_from_task_id=draft_from_task_id,
            prompt=prompt,
            model=model,
            images=image,
            quality=quality,
            reference_videos=reference_video,
            reference_audios=reference_audio,
            video=video,
            task_id=task_id,
            audio=audio,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            seed=seed,
            keyframes=keyframe,
            public_figure_threshold=public_figure_threshold,
            generate_audio=generate_audio,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("from-image")
def video_from_image(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    prompt: Annotated[Optional[str], typer.Argument()] = None,
    model: str = "ltx23",
    quality: Annotated[
        Optional[str], typer.Option(help="FLUX 3.1 quality: fast or high.")
    ] = None,
    duration: Optional[int] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Annotated[Optional[str], typer.Option("--aspect-ratio")] = None,
    seed: Optional[int] = None,
    generate_audio: Annotated[
        Optional[bool], typer.Option("--generate-audio/--no-generate-audio")
    ] = None,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    draft: DraftOption = None,
    draft_from_task_id: DraftFromTaskOption = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Start image-to-video generation."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_video_generate(
            draft=draft,
            draft_from_task_id=draft_from_task_id,
            prompt=prompt,
            model=model,
            quality=quality,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            image=image,
            seed=seed,
            generate_audio=generate_audio,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("first-last")
def video_first_last(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    last_image: Annotated[str, typer.Option("--last-image")],
    prompt: Annotated[Optional[str], typer.Argument()] = None,
    model: str = "ltx23",
    duration: Optional[int] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Annotated[Optional[str], typer.Option("--aspect-ratio")] = None,
    seed: Optional[int] = None,
    generate_audio: Annotated[
        Optional[bool], typer.Option("--generate-audio/--no-generate-audio")
    ] = None,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    draft: DraftOption = None,
    draft_from_task_id: DraftFromTaskOption = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Generate video between first and last frames."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_video_generate(
            draft=draft,
            draft_from_task_id=draft_from_task_id,
            prompt=prompt,
            model=model,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            image=image,
            last_image=last_image,
            seed=seed,
            generate_audio=generate_audio,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("upscale")
def video_upscale(
    ctx: typer.Context,
    video: Annotated[Optional[str], typer.Option("--video")] = None,
    task_id: Annotated[Optional[str], typer.Option("--task-id")] = None,
    model: str = "seedvr2",
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    resolution: Annotated[
        str,
        typer.Option(
            "--resolution",
            help=(
                "720p, 1080p, 1440p, or 4k (Topaz only). "
                "SeedVR2: up to 20s at 1080p, 10s at 1440p."
            ),
        ),
    ] = "1080p",
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Start video upscale from a URL/file or task_id.

    SeedVR2 accepts source videos up to 20 seconds at 1080p or 10 seconds at
    1440p, inclusive.
    """

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_video_upscale(
            video=video,
            task_id=task_id,
            resolution=resolution,
            model=model,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@lipsync_app.command("video")
def lipsync_video(
    ctx: typer.Context,
    video: Annotated[str, typer.Option("--video")],
    audio: Annotated[str, typer.Option("--audio")],
    model: Optional[str] = None,
    resolution: str = "480p",
    prompt: Optional[str] = None,
    seed: int = -1,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Synchronize lips in a video using an audio track."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_lipsync_video(
            model=model,
            video=video,
            audio=audio,
            resolution=resolution,
            prompt=prompt,
            seed=seed,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@lipsync_app.command("image")
def lipsync_image(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    audio: Annotated[Optional[str], typer.Option("--audio")] = None,
    model: str = "inftalk",
    resolution: Optional[str] = None,
    text: Optional[str] = None,
    voice_id: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    expressiveness: Annotated[
        Optional[str],
        typer.Option(
            help="Avatar 4: low, medium, high; Avatar 6/Turbo: default, less."
        ),
    ] = None,
    prompt: Optional[str] = None,
    seed: Optional[int] = None,
    callback_url: Annotated[Optional[str], typer.Option("--callback-url")] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Create a lipsync video from a still image and audio."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_lipsync_image(
            image=image,
            audio=audio,
            text=text,
            voice_id=voice_id,
            aspect_ratio=aspect_ratio,
            expressiveness=expressiveness,
            model=model,
            resolution=resolution,
            prompt=prompt,
            seed=seed,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("translate")
def video_translate(
    ctx: typer.Context,
    video: Annotated[str, typer.Option("--video")],
    output_language: Annotated[str, typer.Option("--output-language")],
    model: str = "heygen-speed",
    callback_url: Optional[str] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Translate a video to one target language using HeyGen."""
    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_video_translate(
            video=video,
            output_language=output_language,
            model=model,
            callback_url=callback_url,
            execution=runtime.execution_options(),
        ),
    )


@video_app.command("translation-languages")
def translation_languages(
    ctx: typer.Context,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """List supported HeyGen translation languages."""
    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(ctx, lambda: runtime.services().list_translation_languages())


@lipsync_app.command("heygen-voices")
def heygen_voices(
    ctx: typer.Context,
    language: Optional[str] = None,
    limit: int = 20,
    token: Optional[str] = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """List public HeyGen voices, optionally filtered by language."""
    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().list_heygen_voices(
            language=language,
            limit=limit,
            token=token,
        ),
    )


@audio_app.command("transcribe")
def audio_transcribe(
    ctx: typer.Context,
    audio: Annotated[str, typer.Option("--audio")],
    language: str = "auto",
    hints: str = "",
    denoise: bool = True,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Start speech transcription for an audio file."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_audio_transcribe(
            audio=audio,
            language=language,
            hints=hints,
            denoise=denoise,
            execution=runtime.execution_options(),
        ),
    )


@audio_app.command("tts-create")
def tts_create(
    ctx: typer.Context,
    text: Annotated[Optional[str], typer.Option("--text")] = None,
    text_file: Annotated[Optional[Path], typer.Option("--text-file")] = None,
    model: Optional[str] = None,
    voice_id: Optional[str] = None,
    speaker: Optional[str] = None,
    style: Optional[str] = None,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    seed: Optional[int] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Create speech using Qwen presets or a saved ElevenLabs voice."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_tts_create(
            text=text,
            text_file=text_file,
            model=model,
            voice_id=voice_id,
            speaker=speaker,
            style=style,
            language=language,
            prompt=prompt,
            seed=seed,
            execution=runtime.execution_options(),
        ),
    )


@audio_app.command("tts-clone")
def tts_clone(
    ctx: typer.Context,
    audio: Annotated[Optional[str], typer.Option("--audio")] = None,
    voice_id: Optional[str] = None,
    text: Annotated[Optional[str], typer.Option("--text")] = None,
    text_file: Annotated[Optional[Path], typer.Option("--text-file")] = None,
    model: str = "qwen3",
    language: Optional[str] = None,
    seed: Optional[int] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Create speech from text using a cloned voice sample."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_tts_clone(
            audio=audio,
            voice_id=voice_id,
            text=text,
            text_file=text_file,
            model=model,
            language=language,
            seed=seed,
            execution=runtime.execution_options(),
        ),
    )


@audio_app.command("tts-design")
def tts_design(
    ctx: typer.Context,
    text: Annotated[Optional[str], typer.Option("--text")] = None,
    text_file: Annotated[Optional[Path], typer.Option("--text-file")] = None,
    model: str = "qwen3",
    character: Optional[str] = None,
    style: Optional[str] = None,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    seed: Optional[int] = None,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Design voice previews from a description."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )
    run_action(
        ctx,
        lambda: runtime.services().execute_tts_design(
            text=text,
            text_file=text_file,
            model=model,
            character=character,
            style=style,
            language=language,
            prompt=prompt,
            seed=seed,
            execution=runtime.execution_options(),
        ),
    )


@audio_app.command("tts-voice")
def tts_voice(
    ctx: typer.Context,
    name: Annotated[str, typer.Option("--name")],
    audio: Annotated[list[str], typer.Option("--audio")] = [],
    provider: Optional[str] = None,
    preview_id: Optional[str] = None,
    description: str = "",
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Save a voice from audio samples or a design preview."""
    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().execute_tts_voice(
            name=name,
            audio=audio,
            provider=provider,
            preview_id=preview_id,
            description=description,
        ),
    )


@audio_app.command("tts-voices")
def tts_voices(
    ctx: typer.Context,
    provider: str = "labs",
    offset: int = 0,
    limit: int = 50,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """List presets and saved voices for a provider."""
    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().list_tts_voices(
            provider=provider,
            offset=offset,
            limit=limit,
        ),
    )


@audio_app.command("tts-delete")
def tts_delete(
    ctx: typer.Context,
    voice_id: Annotated[str, typer.Option("--voice-id")],
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Delete an owned saved voice."""
    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(ctx, lambda: runtime.services().delete_tts_voice(voice_id=voice_id))


@app.command("balance")
def balance(
    ctx: typer.Context,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Show the account balance in USD and the owner's email."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(ctx, lambda: runtime.services().get_balance())


@app.command("status")
def status(
    ctx: typer.Context,
    task_id: str,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Show task status once; --download waits for completion first."""

    runtime = apply_common_options(
        ctx, download=download, output_json=output_json, jq_expr=jq_expr
    )

    def action() -> Any:
        return runtime.services().get_task_status(
            task_id=task_id,
            execution=runtime.execution_options(wait=False),
        )

    run_action(ctx, action)


@app.command("wait")
def wait_command(
    ctx: typer.Context,
    task_id: str,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Wait for an existing async task to finish."""

    runtime = apply_common_options(
        ctx, download=download, output_json=output_json, jq_expr=jq_expr
    )
    run_action(
        ctx,
        lambda: runtime.services().wait_for_task(
            task_id=task_id,
            execution=runtime.execution_options(wait=True),
        ),
    )


@app.command("keywords")
def keywords(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    lang: str = "en",
    num_keywords: Optional[int] = None,
    colors: bool = False,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Extract keywords from an image."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().execute_keywords(
            image=image,
            lang=lang,
            num_keywords=num_keywords,
            colors=colors,
        ),
    )


@app.command("quality")
def quality(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Score technical image quality."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().execute_quality(image=image),
    )


@app.command("quality-ugc")
def quality_ugc(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Score UGC image quality."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().execute_quality_ugc(image=image),
    )


@app.command("faces")
def faces(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Detect faces in an image."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(ctx, lambda: runtime.services().execute_faces(image=image))


@app.command("captioning")
def captioning(
    ctx: typer.Context,
    image: Annotated[str, typer.Option("--image")],
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Generate an image caption."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().execute_captioning(image=image),
    )


@app.command("video-keywords")
def video_keywords(
    ctx: typer.Context,
    video: Annotated[str, typer.Option("--video")],
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Extract keywords from a video."""

    runtime = apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)
    run_action(
        ctx,
        lambda: runtime.services().execute_video_keywords(video=video),
    )


@app.command("run")
def generic_run(
    ctx: typer.Context,
    endpoint: str,
    prompt: Annotated[Optional[str], typer.Option("--prompt", "-p")] = None,
    item: Annotated[
        list[str],
        typer.Option(
            "--input",
            "-i",
            help="key=value input. Value is parsed as JSON when possible.",
        ),
    ] = [],
    input_file: Annotated[Optional[Path], typer.Option("--input-file")] = None,
    method: Annotated[Optional[str], typer.Option("--method")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    help_schema: Annotated[bool, typer.Option("--help-schema")] = False,
    estimate_cost: EstimateCostOption = False,
    wait_option: WaitOption = None,
    download: DownloadOption = None,
    output_json: OutputJsonOption = False,
    jq_expr: JqOption = None,
) -> None:
    """Call an endpoint by name/path with a payload from CLI options."""

    runtime = apply_common_options(
        ctx,
        estimate_cost=estimate_cost,
        wait_option=wait_option,
        download=download,
        output_json=output_json,
        jq_expr=jq_expr,
    )

    def action() -> Any:
        return runtime.services().execute_generic(
            endpoint=endpoint,
            payload=parse_generic_payload(
                prompt=prompt, items=item, input_file=input_file
            ),
            method=method,
            execution=runtime.execution_options(),
            dry_run=dry_run,
            help_schema=help_schema,
            client_id_present=runtime.client_id is not None,
            schema_loader=load_schema,
        )

    run_action(ctx, action)


def apply_local_output_options(
    ctx: typer.Context,
    output_json: bool,
    jq_expr: str | None,
) -> None:
    """Apply command-local output flags."""

    apply_common_options(ctx, output_json=output_json, jq_expr=jq_expr)


@mcp_app.command("serve")
def mcp_serve(ctx: typer.Context) -> None:
    """Start the Everypixel MCP server using the stdio transport."""

    runtime = get_runtime(ctx)
    from .mcp_server import create_mcp_server, run_mcp_server

    server = create_mcp_server(
        runtime.services,
        client_id_present=runtime.client_id is not None,
    )
    run_mcp_server(server)


@docs_app.command("openapi")
def docs_openapi(
    ctx: typer.Context,
    output_json: Annotated[bool, typer.Option("--output-json", "-j")] = False,
    jq_expr: Annotated[Optional[str], typer.Option("--jq")] = None,
) -> None:
    """Print the OpenAPI schema selected through live/cache/bundled fallback."""

    apply_local_output_options(ctx, output_json, jq_expr)
    runtime = get_runtime(ctx)
    run_action(ctx, lambda: runtime.services().openapi())


@docs_app.command("open")
def docs_open(ctx: typer.Context) -> None:
    """Open API Swagger UI in a browser."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        url = f"{runtime.base_url.rstrip('/')}/v1/docs"
        webbrowser.open(url)
        return {"status": "ok", "url": url}

    run_action(ctx, action)


@docs_app.command("refresh")
def docs_refresh(ctx: typer.Context) -> None:
    """Force-refresh the local OpenAPI schema cache."""

    runtime = get_runtime(ctx)

    def action() -> dict[str, Any]:
        result, path = runtime.services().refresh_openapi()
        schema = serialize_operation_result(result)
        return {
            "status": "ok",
            "source": "live",
            "cache_path": str(path),
            "paths": len(schema.get("paths", {})),
        }

    run_action(ctx, action)


@schema_app.command("refresh")
def schema_refresh(ctx: typer.Context) -> None:
    """Alias for `docs refresh`."""

    docs_refresh(ctx)


@schema_app.command("openapi")
def schema_openapi(
    ctx: typer.Context,
    output_json: Annotated[bool, typer.Option("--output-json", "-j")] = False,
    jq_expr: Annotated[Optional[str], typer.Option("--jq")] = None,
) -> None:
    """Alias for `docs openapi`."""

    docs_openapi(ctx, output_json=output_json, jq_expr=jq_expr)


if __name__ == "__main__":
    app()
