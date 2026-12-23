import httpx
import json
import pytest
import respx
from pathlib import Path
from typer.testing import CliRunner

from everypixel_cli.cli import app
from everypixel_cli.client import APIClient
from everypixel_cli.errors import CLIError
from everypixel_cli.openapi import bundled_schema


FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


def invoke_json(args, monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    result = runner.invoke(
        app,
        ["--base-url", "https://api.test", "--output-json", "--no-wait", *args],
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def mock_async_post(path: str):
    return respx.post(f"https://api.test{path}").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )


def request_json(route):
    return json.loads(route.calls[0].request.content)


def request_multipart_body(route):
    return route.calls[0].request.content


@pytest.mark.parametrize(
    ("model", "canonical"),
    [
        ("grok", "grok-imagine"),
        ("grok-imagine", "grok-imagine"),
        ("grok-imagine-2", "grok-imagine-2"),
        ("grok-imagine-2-low", "grok-imagine-2-low"),
    ],
)
@respx.mock
def test_grok_image_models_and_generic_aliases(model, canonical, monkeypatch):
    route = mock_async_post("/v1/image_generate")
    invoke_json(
        ["image", "generate", "a lake", "--model", model, "--resolution", "2k"],
        monkeypatch,
    )
    specialized = request_json(route)
    assert specialized["model"] == canonical
    respx.get("https://api.test/v1/openapi.json").respond(
        200,
        json=json.loads(
            (
                Path(__file__).parents[1] / "src/everypixel_cli/resources/openapi.json"
            ).read_text()
        ),
    )
    invoke_json(
        [
            "run",
            "image_generate",
            "--input",
            f"model={model}",
            "--input",
            "prompt=a lake",
            "--input",
            "resolution=2k",
            "--input",
            "future_option=false",
        ],
        monkeypatch,
    )
    generic = json.loads(route.calls[1].request.content)
    assert generic["model"] == canonical
    assert generic["future_option"] is False


@pytest.mark.parametrize(
    "options,fields,expected",
    [
        (["--model", "krea2", "--quality", "low"], {}, ("krea2", "low")),
        (["--model", "krea2"], {"model": "krea2"}, ("krea2", "low")),
        (
            ["--model", "krea2", "--quality", "medium"],
            {"quality": "medium"},
            ("krea2", "medium"),
        ),
        (
            ["--model", "flux2", "--style", "transparent"],
            {"style": "transparent"},
            ("flux2", None),
        ),
    ],
)
@respx.mock
def test_image_generate_explicit_model_and_generic_defaults(
    options, fields, expected, monkeypatch
):
    route = mock_async_post("/v1/image_generate")
    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    invoke_json(["image", "generate", "a lake", *options], monkeypatch)
    body = request_json(route)
    assert (body["model"], body.get("quality")) == expected

    generic_payload = {"prompt": "a lake", **fields}
    items = [
        part
        for key, value in generic_payload.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    invoke_json(["run", "image_generate", *items], monkeypatch)
    if fields.get("model") == "krea2":
        generic_payload.setdefault("quality", expected[1])
    assert json.loads(route.calls[-1].request.content) == generic_payload


@pytest.mark.parametrize("operation", ["generate", "edit"])
@pytest.mark.parametrize(
    ("model", "quality", "expected_quality"),
    [
        ("gpt-image-2", None, "medium"),
        ("gpt-image-2", "low", "low"),
        ("gpt-image-2", "medium", "medium"),
        ("gpt-image-2", "high", "high"),
        ("gpt-image-2.6-sunburst", None, "medium"),
        ("gpt-image-2.6-sunburst", "max", "max"),
        ("gpt-image-2.5-sunburst", None, "medium"),
        ("gpt-image-2.5-sunburst", "xhigh", "xhigh"),
        ("gpt-image-2.5-sunburst", "max", "max"),
        ("gpt-image-2.5-sunburst", "high", "high"),
    ],
)
@respx.mock
def test_gpt_image_quality_matches_generic_requests(
    operation, model, quality, expected_quality, monkeypatch
):
    route = mock_async_post(f"/v1/image_{operation}")
    source = "https://img.test/source.png"
    options = ["--image", source] if operation == "edit" else []
    if quality is not None:
        options += ["--quality", quality]
    invoke_json(["image", operation, "a lake", "--model", model, *options], monkeypatch)
    body = request_json(route)
    assert body["model"] == model
    assert body["quality"] == expected_quality
    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    payload = {**body, "model": model, "future_option": False}
    payload.pop("quality")
    if quality is not None:
        payload["quality"] = quality
    items = [
        part
        for key, value in payload.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    for endpoint in (f"image_{operation}", f"/v1/image_{operation}"):
        invoke_json(["run", endpoint, *items], monkeypatch)
        assert json.loads(route.calls[-1].request.content) == {
            **body,
            "future_option": False,
        }


@pytest.mark.parametrize("operation", ["generate", "edit"])
@pytest.mark.parametrize(
    "fields",
    [
        {"model": "gpt-image-2", "quality": "max"},
        {"model": "gpt-image-2.5-sunburst", "quality": "invalid"},
        {"model": "flux2", "quality": "high"},
        {"model": "grok-imagine", "image_size": "portrait_5_4"},
        {"model": "seedream-5.5", "resolution": "4k"},
        {"model": "gpt-image-2.5-sunburst", "resolution": "4k"},
        {
            "model": "gpt-image-2.5-sunburst",
            "resolution": "3k",
            "image_size": "landscape_16_9",
        },
    ],
)
@respx.mock
def test_image_invalid_quality_and_size_fail_before_http(operation, fields):
    image = "https://img.test/source.png"
    payload = {"prompt": "a lake", **fields}
    options = [
        part
        for key, value in fields.items()
        for part in ("--size" if key == "image_size" else f"--{key}", value)
    ]
    if operation == "edit":
        options += ["--image", image]
        payload["image_urls"] = [image]
    items = [
        part
        for key, value in payload.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    for command in (
        ["image", operation, "a lake", *options],
        ["run", f"/v1/image_{operation}", *items],
    ):
        result = runner.invoke(app, ["--base-url", "https://api.test", "-j", *command])
        assert result.exit_code == 2, result.output
        assert json.loads(result.stdout)["error"]["code"] == "validation_error"
        assert result.stderr == ""
    assert not respx.calls


@pytest.mark.parametrize("model", ["topaz-prob-4", "topaz-slp-2.5", "topaz-ast-2"])
@respx.mock
def test_topaz_upscale_4k(model, monkeypatch):
    route = mock_async_post("/v1/video_upscale")
    invoke_json(
        [
            "video",
            "upscale",
            "--video",
            str(FIXTURES / "result-1.mp4"),
            "--model",
            model,
            "--resolution",
            "4k",
        ],
        monkeypatch,
    )
    body = request_json(route)
    assert body["model"] == model
    assert body["resolution"] == "4k"
    assert body["video_url"].startswith("data:video/mp4;base64,")


@pytest.mark.parametrize(
    "mode", ["recraftv4_1_vector", "recraftv4_1_pro_vector", "vectorize"]
)
@respx.mock
def test_vector_images_download_svg(mode, monkeypatch, make_temp_dir):
    endpoint = "/v1/image_vectorize" if mode == "vectorize" else "/v1/image_generate"
    route = mock_async_post(endpoint)
    status = respx.get("https://api.test/v1/status").mock(
        side_effect=[
            httpx.Response(200, json={"task_id": "abc", "status": "PENDING"}),
            httpx.Response(
                200,
                json={
                    "task_id": "abc",
                    "status": "SUCCESS",
                    "result": "https://cdn.test/vector",
                },
            ),
        ]
    )
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
    download = respx.get("https://cdn.test/vector").respond(200, content=svg)
    folder = make_temp_dir("vectors")
    if mode == "vectorize":
        args = ["image", "vectorize", str(FIXTURES / "sample.png")]
    else:
        args = [
            "image",
            "generate",
            "a mountain icon",
            "--model",
            mode,
            "--controls",
            '{"colors":[{"rgb":[0,128,255],"weight":0}]}',
            "--seed",
            "0",
        ]
    invoke_json(
        ["--poll-interval", "0.01", *args, "--download", str(folder)], monkeypatch
    )
    assert status.call_count == 2
    assert download.call_count == 1
    files = list(folder.iterdir())
    assert len(files) == 1 and files[0].suffix == ".svg"
    assert files[0].read_bytes() == svg
    body = request_json(route)
    if mode == "vectorize":
        assert body["image_url"].startswith("data:image/png;base64,")
    else:
        assert body["controls"]["colors"][0] == {"rgb": [0, 128, 255], "weight": 0}
        assert body["seed"] == 0
        assert "resolution" not in body


@pytest.mark.parametrize("command", ["tts-create", "tts-clone", "tts-design"])
@pytest.mark.parametrize("source", ["text", "file", "generic"])
@respx.mock
def test_tts_preserves_text_and_rejects_qwen_over_limit(
    command, source, monkeypatch, make_temp_dir
):
    route = mock_async_post(f"/v1/{command.replace('-', '_')}")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")

    def arguments(text):
        audio = (
            ["--audio", str(FIXTURES / "result-2.mp3")]
            if command == "tts-clone"
            else []
        )
        if source == "generic":
            return [
                "run",
                f"/v1/{command.replace('-', '_')}",
                "--input",
                f"text={text}",
                "--input",
                "model=qwen3",
                *(
                    ["--input", "audio_url=https://cdn.test/audio.mp3"]
                    if command == "tts-clone"
                    else []
                ),
            ]
        if source == "file":
            path = folder / "text.txt"
            path.write_text(text, encoding="utf-8")
            return [
                "audio",
                command,
                "--model",
                "qwen3",
                *audio,
                "--text-file",
                str(path),
            ]
        return ["audio", command, "--model", "qwen3", *audio, "--text", text]

    folder = make_temp_dir("tts-text")
    text = "я" * 199 + " "
    invoke_json(arguments(text), monkeypatch)
    assert request_json(route)["text"] == text
    assert route.call_count == 1

    result = runner.invoke(
        app,
        ["--base-url", "https://api.test", "-j", "--no-wait", *arguments(text + "я")],
    )
    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert route.call_count == 1


@pytest.mark.parametrize(
    "args",
    [
        [
            "image",
            "generate",
            "x",
            "--model",
            "gemini-3.1-flash-lite",
            "--resolution",
            "2k",
        ],
        [
            "image",
            "edit",
            "x",
            "--model",
            "gemini-3.1-flash-lite",
            "--resolution",
            "4k",
            "--image",
            "https://img.test/a.png",
        ],
        ["image", "generate", "x", "--model", "flux3", "--resolution", "3k"],
        [
            "image",
            "generate",
            "x",
            "--model",
            "flux3",
            "--image",
            "https://img.test/a.png",
        ],
        [
            "image",
            "edit",
            "x",
            "--model",
            "seedream-5-flash",
            "--image",
            "https://img.test/a.png",
            "--resolution",
            "4k",
        ],
        [
            "image",
            "edit",
            "x",
            "--model",
            "flux3",
            *[
                part
                for _ in range(11)
                for part in ("--image", "https://img.test/a.png")
            ],
        ],
        ["video", "generate", "x", "--model", "veo-3.1"],
        ["video", "generate", "x", "--model", "kling-2.6"],
        ["video", "generate", "x", "--model", "kling-4", "--generate-audio"],
        [
            "video",
            "generate",
            "x",
            "--model",
            "flux3.1",
            "--image",
            "https://img.test/first.png",
            "--reference-audio",
            "https://cdn.test/reference.mp3",
        ],
        [
            "video",
            "edit",
            "x",
            "--model",
            "flux3.1",
            "--video",
            "https://cdn.test/source.mp4",
        ],
        ["video", "edit", "x", "--model", "kling-4"],
        ["video", "edit", "x", "--model", "gemini-omni-1.2-flash"],
        [
            "video",
            "edit",
            "x",
            "--model",
            "gemini-omni-1.2-flash",
            "--task-id",
            "invalid",
        ],
        [
            "video",
            "edit",
            "x",
            "--model",
            "gemini-omni-1.2-flash",
            "--task-id",
            "11111111-2222-4333-8444-555555555555",
            "--duration",
            "5",
        ],
        [
            "video",
            "edit",
            "x",
            "--model",
            "gemini-omni-1.2-flash",
            "--video",
            "https://cdn.test/v.mp4",
        ],
        [
            "video",
            "edit",
            "x",
            "--model",
            "seedance2",
            "--task-id",
            "11111111-2222-4333-8444-555555555555",
            "--video",
            "https://cdn.test/v.mp4",
        ],
        ["image", "generate", "x", "--model", "wan22"],
        ["image", "generate", "x", "--model", "grok_quality"],
        ["image", "generate", "x", "--model", "zimage"],
        ["image", "generate", "x", "--model", "krea2", "--style", "instagram"],
        ["image", "generate", "x", "--model", "krea2", "--controls", "{}"],
        ["image", "generate", "x", "--model", "gpt-image-2-high"],
        [
            "image",
            "edit",
            "x",
            "--image",
            "https://img.test/a.png",
            "--model",
            "gpt-image-2.5-sunburst-max",
        ],
        [
            "image",
            "generate",
            "x",
            "--model",
            "recraftv4_1_vector",
            "--resolution",
            "2k",
        ],
        [
            "image",
            "generate",
            "x",
            "--model",
            "recraftv4_1_vector",
            "--controls",
            '{"colors":[{"rgb":[0,0,0],"weight":0.7},{"rgb":[255,255,255],"weight":0.4}]}',
        ],
        [
            "image",
            "edit",
            "x",
            "--image",
            "https://img.test/a.png",
            "--megapixel-ratio",
            "1.6",
        ],
        ["video", "upscale", "--task-id", "abc", "--resolution", "4k"],
        ["video", "generate", "x", "--model", "minimax-h3", "--duration", "2"],
        ["video", "generate", " ", "--model", "minimax-h3"],
        ["video", "generate", "x", "--model", "minimax-h3", "--no-generate-audio"],
        ["video", "generate", "x", "--model", "pixverse-v7", "--duration", "61"],
        [
            "video",
            "generate",
            "--model",
            "pixverse-v7",
            "--reference-image",
            "https://img.test/reference.png",
        ],
        [
            "video",
            "generate",
            "x",
            "--model",
            "pixverse-v7",
            "--last-image",
            "https://img.test/last.png",
        ],
        [
            "video",
            "generate",
            "--model",
            "pixverse-v7",
            "--reference-audio",
            "https://cdn.test/reference.mp3",
            "--aspect-ratio",
            "auto",
        ],
        [
            "video",
            "generate",
            "x",
            "--model",
            "ltx23",
            "--last-image",
            "https://img.test/last.png",
        ],
        [
            "video",
            "generate",
            "--model",
            "happywan",
            "--last-image",
            "https://img.test/last.png",
            "--reference-audio",
            "https://cdn.test/reference.mp3",
        ],
        [
            "lipsync",
            "image",
            "--model",
            "minimax-h3-turbo",
            "--image",
            "https://img.test/face.jpg",
            "--audio",
            "https://cdn.test/voice.mp3",
            "--resolution",
            "480p",
        ],
        [
            "video",
            "generate",
            "x",
            "--model",
            "wan3.0",
            "--reference-audio",
            "https://cdn.test/reference.mp3",
        ],
        ["video", "generate", "x", "--model", "seedance2", "--duration", "30"],
        ["video", "generate", "x", "--model", "seedance2.5", "--resolution", "4k"],
        ["video", "generate", "x", "--model", "grok15"],
        [
            "video",
            "edit",
            "x",
            "--model",
            "flux3",
            "--video",
            "https://cdn.test/v.mp4",
            "--duration",
            "20",
        ],
        [
            "video",
            "edit",
            "x",
            "--model",
            "flux3",
            "--video",
            "https://cdn.test/v.mp4",
            "--image",
            "https://img.test/a.png",
        ],
    ],
)
@respx.mock
def test_updated_contract_rejects_invalid_cli_inputs_before_http(args):
    result = runner.invoke(
        app, ["--base-url", "https://api.test", "-j", "--no-wait", *args]
    )
    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not respx.calls


@respx.mock
def test_basic_auth_header_sent():
    route = respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )

    client = APIClient(
        base_url="https://api.test", client_id="id", client_secret="secret"
    )
    response = client.request("POST", "/v1/image_generate", json={"prompt": "x"})

    assert response["task_id"] == "abc"
    assert route.calls[0].request.headers["authorization"].startswith("Basic ")


@respx.mock
def test_status_success_response():
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out.png",
            },
        )
    )

    client = APIClient(base_url="https://api.test", client_id=None, client_secret=None)

    assert client.get_status("abc")["status"] == "SUCCESS"


@respx.mock
def test_auth_check_uses_dedicated_endpoint():
    route = respx.get("https://api.test/v1/auth/check").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )

    client = APIClient(
        base_url="https://api.test", client_id="id", client_secret="secret"
    )

    client.check_auth()

    assert route.called


@respx.mock
def test_auth_check_does_not_fall_back_when_endpoint_is_missing():
    respx.get("https://api.test/v1/auth/check").mock(
        return_value=httpx.Response(404, json={"detail": "Not found"})
    )
    fallback = respx.get("https://api.test/v1/quality").mock(
        return_value=httpx.Response(200, json={"status": True})
    )

    client = APIClient(
        base_url="https://api.test", client_id="id", client_secret="secret"
    )

    with pytest.raises(CLIError) as exc_info:
        client.check_auth()

    assert exc_info.value.code == "not_found"
    assert not fallback.called


@respx.mock
def test_classic_ml_url_request_uses_get_params():
    route = respx.get("https://api.test/v1/keywords").mock(
        return_value=httpx.Response(200, json={"status": "ok", "keywords": []})
    )

    client = APIClient(
        base_url="https://api.test", client_id="id", client_secret="secret"
    )
    response = client.request(
        "GET",
        "/v1/keywords",
        params={"url": "https://img.test/sample.jpg", "lang": "ru"},
    )

    assert response["status"] == "ok"
    assert route.calls[0].request.url.params["url"] == "https://img.test/sample.jpg"
    assert route.calls[0].request.url.params["lang"] == "ru"


@respx.mock
def test_classic_ml_local_file_request_uses_multipart_data_field():
    route = respx.post("https://api.test/v1/keywords").mock(
        return_value=httpx.Response(200, json={"status": "ok", "keywords": []})
    )

    client = APIClient(
        base_url="https://api.test", client_id="id", client_secret="secret"
    )
    with (FIXTURES / "sample.png").open("rb") as file_handle:
        response = client.request(
            "POST", "/v1/keywords", files={"data": ("sample.png", file_handle)}
        )

    assert response["status"] == "ok"
    body = route.calls[0].request.content
    assert b'name="data"; filename="sample.png"' in body
    assert b"png-bytes" in body


@respx.mock
def test_keywords_cli_url_uses_get_with_params(monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    route = respx.get("https://api.test/v1/keywords").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "keywords": [{"keyword": "cat", "score": 0.9}]}
        )
    )

    payload = invoke_json(
        [
            "keywords",
            "--image",
            "https://img.test/sample.jpg",
            "--lang",
            "ru",
            "--num-keywords",
            "10",
            "--colors",
        ],
        monkeypatch,
    )

    params = route.calls[0].request.url.params
    assert payload["keywords"][0]["keyword"] == "cat"
    assert params["url"] == "https://img.test/sample.jpg"
    assert params["lang"] == "ru"
    assert params["num_keywords"] == "10"
    assert params["colors"] == "true"


@respx.mock
def test_quality_cli_local_file_uses_multipart(monkeypatch):
    route = respx.post("https://api.test/v1/quality").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "quality": {"score": 0.5}}
        )
    )

    payload = invoke_json(
        ["quality", "--image", str(FIXTURES / "sample.png")], monkeypatch
    )

    assert payload["quality"]["score"] == 0.5
    assert b'name="data"; filename="sample.png"' in request_multipart_body(route)


@respx.mock
def test_quality_ugc_cli_url_uses_get(monkeypatch):
    route = respx.get("https://api.test/v1/quality_ugc").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "quality": {"score": 0.7, "class": "high"}}
        )
    )

    payload = invoke_json(
        ["quality-ugc", "--image", "https://img.test/sample.jpg"], monkeypatch
    )

    assert payload["quality"]["class"] == "high"
    assert route.calls[0].request.url.params["url"] == "https://img.test/sample.jpg"


@respx.mock
def test_faces_cli_local_file_uses_multipart(monkeypatch):
    route = respx.post("https://api.test/v1/faces").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "faces": [{"score": 0.91}]}
        )
    )

    payload = invoke_json(
        ["faces", "--image", str(FIXTURES / "sample.png")], monkeypatch
    )

    assert payload["faces"][0]["score"] == 0.91
    assert b'name="data"; filename="sample.png"' in request_multipart_body(route)


@respx.mock
def test_video_keywords_cli_local_file_uses_multipart(monkeypatch):
    route = respx.post("https://api.test/v1/video_keywords").mock(
        return_value=httpx.Response(
            200,
            json={"status": "ok", "keywords": [{"keyword": "motion", "score": 0.8}]},
        )
    )

    payload = invoke_json(
        ["video-keywords", "--video", str(FIXTURES / "sample.png")], monkeypatch
    )

    assert payload["keywords"][0]["keyword"] == "motion"
    assert b'name="data"; filename="sample.png"' in request_multipart_body(route)


@respx.mock
def test_captioning_cli_url_uses_get(monkeypatch):
    route = respx.get("https://api.test/v1/image_captioning").mock(
        return_value=httpx.Response(
            200, json={"status": True, "result": {"caption": "A cat"}}
        )
    )

    payload = invoke_json(
        ["captioning", "--image", "https://img.test/sample.jpg"], monkeypatch
    )

    assert payload["result"]["caption"] == "A cat"
    assert route.calls[0].request.url.params["url"] == "https://img.test/sample.jpg"


@respx.mock
def test_generic_run_raw_path_mode_posts_without_openapi_lookup(monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    route = respx.post("https://api.test/v1/custom").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--output-json",
            "run",
            "/v1/custom",
            "--method",
            "POST",
            "-i",
            "count=1",
        ],
    )

    assert result.exit_code == 0
    assert '"status": "ok"' in result.stdout
    assert route.calls[0].request.content == b'{"count":1}'


def test_generic_run_merge_order_in_dry_run():
    result = runner.invoke(
        app,
        [
            "--output-json",
            "run",
            "/v1/custom",
            "--method",
            "POST",
            "--input-file",
            str(FIXTURES / "payload.json"),
            "-i",
            "count=1",
            "-p",
            "from-prompt",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["body"] == {"prompt": "from-prompt", "count": 1}


@pytest.mark.parametrize("output", ["json", "human"])
@respx.mock
def test_generic_run_no_wait_returns_created_task(monkeypatch, output):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(
            200, json={"task_id": "abc", "status": "PENDING", "estimated_cost": "0"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "run",
            "/v1/image_generate",
            "--method",
            "POST",
            "-i",
            "prompt=woman",
            "--no-wait",
            *(["--output-json"] if output == "json" else []),
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert len(respx.calls) == 1
    if output == "json":
        assert json.loads(result.stdout) == {
            "task_id": "abc",
            "status": "PENDING",
            "estimated_cost": "0",
        }
    else:
        assert "abc" in result.stdout
        assert "estimated_cost $0" in " ".join(result.stdout.split())
        assert "billed_cost" not in result.stdout


@respx.mock
def test_generic_run_waits_by_default(monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out.png",
            },
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "run",
            "/v1/image_generate",
            "--method",
            "POST",
            "-i",
            "prompt=woman",
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "SUCCESS"


@respx.mock
def test_generic_run_wait_output_json(monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out.png",
            },
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "run",
            "/v1/image_generate",
            "--method",
            "POST",
            "-i",
            "prompt=woman",
            "--wait",
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["result"] == "https://cdn.test/out.png"


@respx.mock
def test_generic_run_wait_download(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("generic-wait-download")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out",
            },
        )
    )
    respx.get("https://cdn.test/out").mock(
        return_value=httpx.Response(
            200, content=b"generated-image", headers={"content-type": "image/png"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "run",
            "/v1/image_generate",
            "--method",
            "POST",
            "-i",
            "prompt=woman",
            "--wait",
            "--download",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (output_dir / "abc.png").read_bytes() == b"generated-image"


@respx.mock
def test_mirelo_soundtrack_download_uses_wav(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("mirelo-soundtrack")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    route = mock_async_post("/v1/video_soundtrack")
    respx.get("https://api.test/v1/status").respond(
        200,
        json={"task_id": "abc", "status": "SUCCESS", "result": "https://cdn.test/out"},
    )
    respx.get("https://cdn.test/out").respond(200, content=b"audio")
    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "-j",
            "run",
            "video_soundtrack",
            "-i",
            "model=mirelo-sfx",
            "-i",
            f"video_url={FIXTURES / 'result-1.mp4'}",
            "--download",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert request_json(route)["video_url"].startswith("data:video/mp4;base64,")
    assert (output_dir / "abc.wav").read_bytes() == b"audio"


@respx.mock
def test_generic_run_wait_download_output_json(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("generic-wait-download-json")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out",
            },
        )
    )
    respx.get("https://cdn.test/out").mock(
        return_value=httpx.Response(
            200, content=b"generated-image", headers={"content-type": "image/png"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "run",
            "/v1/image_generate",
            "--method",
            "POST",
            "-i",
            "prompt=woman",
            "--wait",
            "--download",
            str(output_dir),
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["downloaded"] == [str(output_dir / "abc.png")]


@respx.mock
def test_generic_run_jq(monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").mock(
        return_value=httpx.Response(200, json={"task_id": "abc", "status": "PENDING"})
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "run",
            "/v1/image_generate",
            "--method",
            "POST",
            "-i",
            "prompt=woman",
            "--no-wait",
            "--jq",
            ".task_id",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == "abc"


@respx.mock
def test_image_generate_payload(monkeypatch):
    route = mock_async_post("/v1/image_generate")

    payload = invoke_json(
        [
            "image",
            "generate",
            "product photo",
            "--model",
            "flux2",
            "--size",
            "landscape_4_3",
            "--style",
            "transparent",
            "--seed",
            "123",
        ],
        monkeypatch,
    )

    assert payload == {"task_id": "abc", "status": "PENDING"}
    assert request_json(route) == {
        "prompt": "product photo",
        "model": "flux2",
        "image_size": "landscape_4_3",
        "style": "transparent",
        "resolution": "1k",
        "seed": 123,
    }


@pytest.mark.parametrize(
    ("model", "resolution"),
    [
        ("seedream-5", "2k"),
        ("seedream-5-flash", "2k"),
        ("seedream-5.5", "2k"),
        ("flux3", "1k"),
        ("gemini-nano-banana-2.1", "1k"),
        ("gemini-3.1-flash-lite", "1k"),
    ],
)
@respx.mock
def test_image_generate_uses_provider_default_resolution(
    model, resolution, monkeypatch
):
    route = mock_async_post("/v1/image_generate")

    invoke_json(
        ["image", "generate", "product photo", "--model", model],
        monkeypatch,
    )

    assert request_json(route)["resolution"] == resolution


@respx.mock
def test_wan_image_generate_uses_provider_default_resolution(monkeypatch):
    route = mock_async_post("/v1/image_generate")

    invoke_json(
        ["image", "generate", "product photo", "--model", "wan2.7"],
        monkeypatch,
    )

    body = request_json(route)
    assert body["model"] == "wan2.7"
    assert body["resolution"] == "2k"


@pytest.mark.parametrize("operation", ["generate", "edit"])
@pytest.mark.parametrize(
    "model,resolution,quality",
    [("gemini-nano-banana-3", "8k", None), ("flux3.1", "1.5k", "fast")],
)
@respx.mock
def test_image_provider_resolution_and_quality(
    operation, model, resolution, quality, monkeypatch
):
    route = mock_async_post(f"/v1/image_{operation}")
    source = "https://img.test/source.png"
    media = ["--image", source] if operation == "edit" else []
    options = ["--quality", quality] if quality else []

    invoke_json(
        [
            "image",
            operation,
            "a lake",
            "--model",
            model,
            "--resolution",
            resolution,
            *media,
            *options,
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["model"] == model
    assert body["resolution"] == resolution
    assert body.get("quality") == quality
    if operation == "edit":
        assert body["image_urls"] == [source]


@pytest.mark.parametrize(
    ("model", "count", "resolution", "size"),
    [
        ("flux2", 5, None, None),
        ("qwen", 3, None, None),
        ("gpt-image-2.5-sunburst", 16, "3k", "landscape_5_4"),
        ("gemini-3-pro", 14, "4k", None),
        ("flux3", 10, "4k", None),
        ("gemini-nano-banana-2.1", 14, "4k", None),
        ("gemini-3.1-flash-lite", 14, "1k", None),
        ("seedream-5-flash", 10, "2k", None),
        ("seedream-5.5", 10, "1.5k", "portrait_5_4"),
    ],
)
@respx.mock
def test_image_edit_accepts_expanded_input_limits(
    model, count, resolution, size, monkeypatch
):
    route = mock_async_post("/v1/image_edit")

    invoke_json(
        [
            "image",
            "edit",
            "make it brighter",
            *[
                value
                for _ in range(count)
                for value in ("--image", "https://img.test/source.png")
            ],
            "--model",
            model,
            *(["--resolution", resolution] if resolution is not None else []),
            *(["--size", size] if size is not None else []),
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["model"] == model
    assert body.get("resolution") == resolution
    assert body.get("image_size") == size
    assert len(body["image_urls"]) == count
    if model in {"flux2", "qwen"}:
        assert body["megapixel_ratio"] == 1.0
        assert "resolution" not in body
    else:
        assert "megapixel_ratio" not in body


@respx.mock
def test_common_output_flag_before_command(monkeypatch):
    route = mock_async_post("/v1/image_generate")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--output-json",
            "--no-wait",
            "image",
            "generate",
            "woman smiling",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "abc", "status": "PENDING"}
    assert request_json(route) == {
        "prompt": "woman smiling",
        "model": "krea2",
        "style": "portrait",
        "quality": "low",
        "image_size": "square",
        "resolution": "1k",
        "seed": -1,
    }


@respx.mock
def test_common_output_flag_after_command(monkeypatch):
    route = mock_async_post("/v1/image_generate")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "image",
            "generate",
            "woman smiling",
            "--model",
            "flux2",
            "--no-wait",
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["task_id"] == "abc"
    assert request_json(route)["prompt"] == "woman smiling"


@respx.mock
def test_multiple_common_flags_after_command(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("multiple-common-flags")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    mock_async_post("/v1/image_generate")
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out",
            },
        )
    )
    respx.get("https://cdn.test/out").mock(
        return_value=httpx.Response(
            200, content=b"generated-image", headers={"content-type": "image/png"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "image",
            "generate",
            "woman smiling",
            "--model",
            "flux2",
            "--download",
            str(output_dir),
            "--output-json",
            "--jq",
            ".downloaded",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [str(output_dir / "abc.png")]


@pytest.mark.parametrize("output", ["json", "human"])
@pytest.mark.parametrize("billed_cost", [None, "0", "0.0760000001"])
@respx.mock
def test_image_generate_wait_polls_until_success(monkeypatch, output, billed_cost):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    respx.post("https://api.test/v1/image_generate").respond(
        200, json={"task_id": "abc", "status": "PENDING", "estimated_cost": "0.08"}
    )
    status = respx.get("https://api.test/v1/status").mock(
        side_effect=[
            httpx.Response(200, json={"task_id": "abc", "status": "PENDING"}),
            httpx.Response(
                200,
                json={
                    "task_id": "abc",
                    "status": "SUCCESS",
                    "result": "https://cdn.test/out.png",
                    "estimated_cost": "0.09",
                    **({"billed_cost": billed_cost} if billed_cost is not None else {}),
                },
            ),
        ]
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            *(["--output-json"] if output == "json" else []),
            "--poll-interval",
            "0.001",
            "image",
            "generate",
            "product photo",
            "--model",
            "flux2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert status.call_count == 2
    if output == "json":
        payload = json.loads(result.stdout)
        assert payload["status"] == "SUCCESS"
        assert payload["result"] == "https://cdn.test/out.png"
        assert "estimated_cost" not in payload
        if billed_cost is None:
            assert "billed_cost" not in payload
        else:
            assert payload["billed_cost"] == billed_cost
    else:
        assert "estimated_cost" not in result.stdout
        if billed_cost is None:
            assert "billed_cost" not in result.stdout
        else:
            assert f"billed_cost ${billed_cost}" in " ".join(result.stdout.split())


@respx.mock
def test_image_generate_wait_downloads_result(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("image-generate-global-download")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    mock_async_post("/v1/image_generate")
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out",
            },
        )
    )
    respx.get("https://cdn.test/out").mock(
        return_value=httpx.Response(
            200, content=b"generated-image", headers={"content-type": "image/png"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--output-json",
            "--poll-interval",
            "0.001",
            "--download",
            str(output_dir),
            "image",
            "generate",
            "product photo",
            "--model",
            "flux2",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["downloaded"] == [str(output_dir / "abc.png")]
    assert (output_dir / "abc.png").read_bytes() == b"generated-image"


@respx.mock
def test_image_generate_download_after_command_uses_task_id_extension(
    monkeypatch, make_temp_dir
):
    output_dir = make_temp_dir("image-generate-local-download")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    mock_async_post("/v1/image_generate")
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200,
            json={
                "task_id": "abc",
                "status": "SUCCESS",
                "result": "https://cdn.test/out",
            },
        )
    )
    respx.get("https://cdn.test/out").mock(
        return_value=httpx.Response(
            200, content=b"generated-image", headers={"content-type": "image/png"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "image",
            "generate",
            "woman smiling",
            "--model",
            "flux2",
            "--download",
            str(output_dir),
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["downloaded"] == [str(output_dir / "abc.png")]
    assert (output_dir / "abc.png").read_bytes() == b"generated-image"


@respx.mock
def test_image_edit_payload_with_local_file(monkeypatch):
    route = mock_async_post("/v1/image_edit")

    invoke_json(
        [
            "image",
            "edit",
            "make it brighter",
            "--image",
            str(FIXTURES / "sample.png"),
            "--model",
            "qwen",
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["prompt"] == "make it brighter"
    assert body["model"] == "qwen"
    assert body["image_urls"][0].startswith("data:image/png;base64,")


@respx.mock
def test_image_upscale_payload_from_task_id(monkeypatch):
    route = mock_async_post("/v1/image_upscale")

    invoke_json(
        ["image", "upscale", "--task-id", "source-task", "--model", "seedvr2"],
        monkeypatch,
    )

    assert request_json(route) == {
        "image_from_task_id": "source-task",
        "model": "seedvr2",
    }


@respx.mock
def test_image_angles_payload(monkeypatch):
    route = mock_async_post("/v1/image_edit_angles")

    invoke_json(
        [
            "image",
            "angles",
            "--image",
            "https://img.test/in.png",
            "--azimuth",
            "right",
            "--elevation",
            "eye_level",
            "--distance",
            "medium",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "image_url": "https://img.test/in.png",
        "azimuth": "right",
        "elevation": "eye_level",
        "distance": "medium",
    }


@respx.mock
def test_image_colors_payload(monkeypatch):
    route = mock_async_post("/v1/image_edit_colors")

    invoke_json(
        [
            "image",
            "colors",
            "--image",
            "https://img.test/in.png",
            "--reference",
            "https://img.test/ref.png",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "image_url": "https://img.test/in.png",
        "image_reference_url": "https://img.test/ref.png",
    }


@respx.mock
def test_video_generate_payload(monkeypatch):
    route = mock_async_post("/v1/video_generate")

    invoke_json(
        [
            "video",
            "generate",
            "drone shot",
            "--model",
            "ltx23",
            "--duration",
            "10",
            "--resolution",
            "720p",
            "--aspect-ratio",
            "16:9",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "prompt": "drone shot",
        "model": "ltx23",
        "duration": 10,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "seed": -1,
    }


@pytest.mark.parametrize("model", ["minimax-h3-turbo", "minimax-h3"])
@respx.mock
def test_video_generate_minimax_reference_payload(model, monkeypatch):
    route = mock_async_post("/v1/video_generate")
    references = {
        "image": [str(FIXTURES / "sample.png")]
        + [f"https://img.test/reference-{index}.png" for index in range(8)],
        "video": [
            str(FIXTURES / "result-1.mp4"),
            "https://cdn.test/reference.mp4",
            "data:video/webm;base64,dmlkZW8=",
        ],
        "audio": [
            str(FIXTURES / "result-2.mp3"),
            "https://cdn.test/reference.mp3",
            "data:audio/wav;base64,YXVkaW8=",
        ],
    }
    options = [
        part
        for media_type, values in references.items()
        for value in values
        for part in (f"--reference-{media_type}", value)
    ]

    invoke_json(
        [
            "video",
            "generate",
            "product shot",
            "--model",
            model,
            *options,
            "--seed",
            "18446744073709551615",
            "--callback-url",
            "https://hooks.test/callback",
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["model"] == model
    assert body["duration"] == 5
    assert body["resolution"] == "768p"
    assert body["aspect_ratio"] == "7:4"
    assert body["seed"] == 18446744073709551615
    for media_type, values in references.items():
        encoded = body[f"reference_{media_type}_urls"]
        assert len(encoded) == len(values)
        assert encoded[0].startswith(f"data:{media_type}/")
        assert encoded[1:] == values[1:]
    assert body["callback_url"] == "https://hooks.test/callback"

    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    generic = {
        **body,
        **{f"reference_{kind}_urls": values for kind, values in references.items()},
    }
    items = [
        part
        for key, value in generic.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    for endpoint in ("video_generate", "/v1/video_generate"):
        invoke_json(["run", endpoint, *items], monkeypatch)
        assert json.loads(route.calls[-1].request.content) == body


@pytest.mark.parametrize(
    "references",
    [
        {"reference_image_urls": ["https://img.test/reference.png"] * 10},
        {"reference_video_urls": ["https://cdn.test/reference.mp4"] * 4},
        {"reference_audio_urls": ["https://cdn.test/reference.mp3"] * 4},
        {
            "image_url": "https://img.test/first.png",
            "reference_video_urls": ["https://cdn.test/reference.mp4"],
        },
        {
            "image_url": "https://img.test/first.png",
            "reference_audio_urls": ["https://cdn.test/reference.mp3"],
        },
        {"reference_video_urls": ["data:audio/wav;base64,YXVkaW8="]},
        {"reference_audio_urls": ["data:video/mp4;base64,dmlkZW8="]},
    ],
)
@respx.mock
def test_minimax_rejects_invalid_references_before_http(references):
    payload = {
        "model": "minimax-h3",
        "prompt": "product shot",
        "duration": 5,
        **references,
    }
    items = [
        part
        for key, value in payload.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "-j",
            "--no-wait",
            "run",
            "/v1/video_generate",
            *items,
        ],
    )
    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not respx.calls


@respx.mock
def test_video_from_image_payload(monkeypatch):
    route = mock_async_post("/v1/video_generate")

    invoke_json(
        [
            "video",
            "from-image",
            "animate",
            "--image",
            "https://img.test/first.png",
            "--model",
            "ltx23",
            "--aspect-ratio",
            "9:16",
            "--seed",
            "42",
            "--callback-url",
            "https://hooks.test/callback",
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["prompt"] == "animate"
    assert body["image_url"] == "https://img.test/first.png"
    assert body["aspect_ratio"] == "9:16"
    assert body["seed"] == 42
    assert body["callback_url"] == "https://hooks.test/callback"


@pytest.mark.parametrize("command", ["generate", "first-last"])
@respx.mock
def test_ltx23_frame_pair_payload(command, monkeypatch):
    route = mock_async_post("/v1/video_generate")

    invoke_json(
        [
            "video",
            command,
            "transition",
            "--image",
            "https://img.test/first.png",
            "--last-image",
            "https://img.test/last.png",
            "--aspect-ratio",
            "1:1",
            "--seed",
            "7",
            "--callback-url",
            "https://hooks.test/callback",
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["model"] == "ltx23"
    assert body["image_url"] == "https://img.test/first.png"
    assert body["image_last_url"] == "https://img.test/last.png"
    assert body["aspect_ratio"] == "1:1"
    assert body["seed"] == 7
    assert body["callback_url"] == "https://hooks.test/callback"


@pytest.mark.parametrize(
    "command,frames,expected",
    [
        ("generate", [], {}),
        (
            "from-image",
            ["--image", "https://img.test/first.png"],
            {"image_url": "https://img.test/first.png"},
        ),
        (
            "first-last",
            [
                "--image",
                "https://img.test/first.png",
                "--last-image",
                "https://img.test/last.png",
            ],
            {
                "image_url": "https://img.test/first.png",
                "image_last_url": "https://img.test/last.png",
            },
        ),
    ],
)
@respx.mock
def test_kling4_video_generation_payload(command, frames, expected, monkeypatch):
    route = mock_async_post("/v1/video_generate")
    invoke_json(
        ["video", command, "animate", "--model", "kling-4", *frames], monkeypatch
    )

    assert request_json(route) == {
        "model": "kling-4",
        "prompt": "animate",
        "duration": 5,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        **expected,
    }


@pytest.mark.parametrize(
    "media,expected",
    [
        (
            ["--last-image", "https://img.test/last.png"],
            {"image_last_url": "https://img.test/last.png"},
        ),
        (
            [
                "--reference-image",
                "https://img.test/reference.png",
                "--reference-video",
                "https://cdn.test/reference.mp4",
                "--reference-audio",
                "https://cdn.test/reference.mp3",
            ],
            {
                "reference_image_urls": ["https://img.test/reference.png"],
                "reference_video_urls": ["https://cdn.test/reference.mp4"],
                "reference_audio_urls": ["https://cdn.test/reference.mp3"],
            },
        ),
    ],
)
@respx.mock
def test_happywan_generation_without_prompt(media, expected, monkeypatch):
    route = mock_async_post("/v1/video_generate")
    invoke_json(
        [
            "video",
            "generate",
            "--model",
            "happywan",
            "--duration",
            "45",
            "--no-generate-audio",
            *media,
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert "prompt" not in body
    assert body == {
        "model": "happywan",
        "duration": 45,
        "resolution": "1080p",
        "aspect_ratio": "adaptive",
        "reference_image_urls": [],
        "reference_video_urls": [],
        "reference_audio_urls": [],
        "generate_audio": False,
        **expected,
    }


@respx.mock
def test_pixverse_video_generate_with_references(monkeypatch):
    route = mock_async_post("/v1/video_generate")
    invoke_json(
        [
            "video",
            "generate",
            "animate",
            "--model",
            "pixverse-v7",
            "--duration",
            "60",
            "--resolution",
            "2k",
            "--aspect-ratio",
            "auto",
            "--reference-image",
            str(FIXTURES / "sample.png"),
            "--reference-audio",
            "https://cdn.test/reference.mp3",
            "--no-generate-audio",
        ],
        monkeypatch,
    )
    body = request_json(route)
    assert body["reference_image_urls"][0].startswith("data:image/png;base64,")
    assert body == {
        "model": "pixverse-v7",
        "prompt": "animate",
        "duration": 60,
        "resolution": "2k",
        "aspect_ratio": "auto",
        "seed": 0,
        "reference_image_urls": body["reference_image_urls"],
        "reference_video_urls": [],
        "reference_audio_urls": ["https://cdn.test/reference.mp3"],
        "generate_audio": False,
    }


@pytest.mark.parametrize(
    "option,field,url",
    [
        ("--image", "image_url", "https://img.test/first.png"),
        ("--reference-audio", "reference_audio_urls", "https://cdn.test/reference.mp3"),
    ],
)
@respx.mock
def test_pixverse_allows_media_only(option, field, url, monkeypatch):
    route = mock_async_post("/v1/video_generate")
    invoke_json(
        ["video", "generate", "--model", "pixverse-v7", option, url], monkeypatch
    )
    body = request_json(route)
    assert body["prompt"] == ""
    assert body[field] == (url if field == "image_url" else [url])
    assert body["resolution"] == "720p"


@respx.mock
def test_flux31_video_generate_uses_provider_controls(monkeypatch):
    route = mock_async_post("/v1/video_generate")
    source = "https://example.test/first.png"
    invoke_json(
        [
            "video",
            "generate",
            "animate",
            "--model",
            "flux3.1",
            "--image",
            source,
            "--quality",
            "fast",
            "--resolution",
            "2k",
            "--aspect-ratio",
            "9:21",
        ],
        monkeypatch,
    )
    assert request_json(route) == {
        "model": "flux3.1",
        "prompt": "animate",
        "image_url": source,
        "duration": 5,
        "quality": "fast",
        "resolution": "2k",
        "aspect_ratio": "9:21",
        "reference_image_urls": [],
        "reference_video_urls": [],
        "reference_audio_urls": [],
    }


@respx.mock
def test_video_upscale_payload(monkeypatch):
    route = mock_async_post("/v1/video_upscale")

    invoke_json(
        ["video", "upscale", "--task-id", "source-task", "--resolution", "1080p"],
        monkeypatch,
    )

    assert request_json(route) == {
        "video_from_task_id": "source-task",
        "model": "seedvr2",
        "resolution": "1080p",
    }


@respx.mock
def test_lipsync_video_payload(monkeypatch):
    route = mock_async_post("/v1/video_lipsync")

    invoke_json(
        [
            "lipsync",
            "video",
            "--video",
            "https://cdn.test/in.mp4",
            "--audio",
            "https://cdn.test/voice.mp3",
            "--resolution",
            "720p",
            "--callback-url",
            "https://hooks.test/callback",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "video_url": "https://cdn.test/in.mp4",
        "audio_url": "https://cdn.test/voice.mp3",
        "resolution": "720p",
        "seed": -1,
        "callback_url": "https://hooks.test/callback",
    }


@pytest.mark.parametrize(
    "model,resolution", [("inftalk", "480p"), ("minimax-h3-turbo", "720p")]
)
@respx.mock
def test_lipsync_image_payload(model, resolution, monkeypatch):
    route = mock_async_post("/v1/image_lipsync")

    invoke_json(
        [
            "lipsync",
            "image",
            "--image",
            "https://img.test/face.jpg",
            "--audio",
            "https://cdn.test/voice.mp3",
            "--model",
            model,
            "--callback-url",
            "https://hooks.test/callback",
        ],
        monkeypatch,
    )

    body = request_json(route)
    assert body["image_url"] == "https://img.test/face.jpg"
    assert body["audio_url"] == "https://cdn.test/voice.mp3"
    assert body["model"] == model
    assert body["resolution"] == resolution
    assert body["callback_url"] == "https://hooks.test/callback"


@respx.mock
def test_audio_transcribe_payload(monkeypatch):
    route = mock_async_post("/v1/transcribe")

    invoke_json(
        [
            "audio",
            "transcribe",
            "--audio",
            "https://cdn.test/speech.mp3",
            "--language",
            "ru",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "audio_url": "https://cdn.test/speech.mp3",
        "language": "ru",
        "hints": "",
        "denoise": True,
    }


@respx.mock
def test_audio_transcribe_downloads_plain_transcript_as_txt(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("asr-plain")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    mock_async_post("/v1/transcribe")
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200, json={"task_id": "abc", "status": "SUCCESS", "result": "hello world"}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "audio",
            "transcribe",
            "--audio",
            "https://cdn.test/speech.mp3",
            "--download",
            str(output_dir),
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["downloaded"] == [str(output_dir / "abc.txt")]
    assert (output_dir / "abc.txt").read_text(encoding="utf-8") == "hello world"


@respx.mock
def test_audio_transcribe_structured_json_keeps_fields(monkeypatch, make_temp_dir):
    output_dir = make_temp_dir("asr-json")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    structured = {
        "text": "hello world",
        "language": "en",
        "segments": [{"start": 0.0, "end": 1.2, "text": "hello world"}],
        "metadata": {"model": "asr"},
    }
    mock_async_post("/v1/transcribe")
    respx.get("https://api.test/v1/status").mock(
        return_value=httpx.Response(
            200, json={"task_id": "abc", "status": "SUCCESS", "result": structured}
        )
    )

    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "--poll-interval",
            "0.001",
            "audio",
            "transcribe",
            "--audio",
            "https://cdn.test/speech.mp3",
            "--download",
            str(output_dir),
            "--output-json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["result"]["segments"][0]["start"] == 0.0
    assert payload["result"]["language"] == "en"
    assert payload["downloaded"] == [str(output_dir / "abc.json")]
    saved = json.loads((output_dir / "abc.json").read_text(encoding="utf-8"))
    assert saved["metadata"]["model"] == "asr"


@respx.mock
def test_tts_create_payload(monkeypatch):
    route = mock_async_post("/v1/tts_create")

    invoke_json(
        [
            "audio",
            "tts-create",
            "--text",
            "Hello",
            "--speaker",
            "ryan",
            "--style",
            "Warm",
            "--language",
            "English",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "text": "Hello",
        "speaker": "ryan",
        "style": "Warm",
        "language": "English",
    }

    invoke_json(["audio", "tts-create", "--text", "я" * 201], monkeypatch)
    assert json.loads(route.calls[1].request.content) == {"text": "я" * 201}


@respx.mock
def test_tts_clone_payload(monkeypatch):
    route = mock_async_post("/v1/tts_clone")

    invoke_json(
        [
            "audio",
            "tts-clone",
            "--audio",
            "https://cdn.test/sample.mp3",
            "--text",
            "Hello",
            "--language",
            "English",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "audio_url": "https://cdn.test/sample.mp3",
        "model": "qwen3",
        "text": "Hello",
        "language": "English",
        "seed": -1,
    }


@respx.mock
def test_tts_design_payload(monkeypatch):
    route = mock_async_post("/v1/tts_design")

    invoke_json(
        [
            "audio",
            "tts-design",
            "--text",
            "Hello",
            "--character",
            "Narrator",
            "--style",
            "Storytelling",
            "--language",
            "English",
        ],
        monkeypatch,
    )

    assert request_json(route) == {
        "model": "qwen3",
        "text": "Hello",
        "character": "Narrator",
        "style": "Storytelling",
        "language": "English",
        "prompt": "",
        "seed": -1,
    }


VOICE_ID = "550e8400-e29b-41d4-a716-446655440000"


@pytest.mark.parametrize(
    ("operation", "model"),
    [
        ("create", "eleven_v4"),
        ("create", "eleven_v4_turbo"),
        ("create", "eleven_v3"),
        ("create", "eleven_v3_conversational"),
        ("create", "eleven_multilingual_v2"),
        ("create", "eleven_flash_v2_5"),
        ("design", "eleven_ttv_v3"),
    ],
)
@respx.mock
def test_elevenlabs_tts_specialized_and_generic_payloads(operation, model, monkeypatch):
    path = f"/v1/tts_{operation}"
    route = mock_async_post(path)
    if operation == "create":
        payload = {"model": model, "voice_id": VOICE_ID, "text": "я" * 2048}
    else:
        payload = {
            "model": model,
            "text": "я" * 100,
            "prompt": "A calm, deep narrator voice",
        }
    arguments = ["audio", f"tts-{operation}"]
    for key, value in payload.items():
        arguments.extend([f"--{key.replace('_', '-')}", value])
    invoke_json(arguments, monkeypatch)
    assert request_json(route) == payload
    generic = ["run", path]
    for key, value in payload.items():
        generic.extend(["--input", f"{key}={value}"])
    generic.extend(["--input", "future_option=false"])
    invoke_json(generic, monkeypatch)
    assert json.loads(route.calls[1].request.content) == {
        **payload,
        "future_option": False,
    }


@respx.mock
def test_tts_clone_saved_reference(monkeypatch):
    route = mock_async_post("/v1/tts_clone")
    invoke_json(
        [
            "audio",
            "tts-clone",
            "--voice-id",
            VOICE_ID,
            "--text",
            "Hello",
            "--seed",
            "0",
        ],
        monkeypatch,
    )
    assert request_json(route) == {
        "model": "qwen3",
        "text": "Hello",
        "voice_id": VOICE_ID,
        "language": "Auto",
        "seed": 0,
    }


@pytest.mark.parametrize("source", ["labs", "elevenlabs", "preview"])
@respx.mock
def test_tts_voice_save_returns_synchronous_card(source, monkeypatch):
    card = {"type": "voice", "voice": {"id": VOICE_ID, "name": "Narrator"}}
    route = respx.post("https://api.test/v1/tts_voice").respond(201, json=card)
    arguments = ["audio", "tts-voice", "--name", "Narrator"]
    if source == "preview":
        arguments.extend(["--preview-id", VOICE_ID])
    else:
        arguments.extend(["--audio", str(FIXTURES / "result-2.mp3")])
        if source == "elevenlabs":
            arguments.extend(
                ["--provider", source, "--audio", "https://cdn.test/sample.wav"]
            )
    assert invoke_json(arguments, monkeypatch) == card
    body = request_json(route)
    if source == "preview":
        assert body == {"name": "Narrator", "description": "", "preview_id": VOICE_ID}
    else:
        assert body["provider"] == source
        assert body["audio_urls"][0].startswith("data:audio/mpeg;base64,")
        assert len(body["audio_urls"]) == (2 if source == "elevenlabs" else 1)
    assert len(respx.calls) == 1


@respx.mock
def test_tts_voice_catalog_and_delete_use_query_parameters(monkeypatch):
    catalog = respx.get("https://api.test/v1/tts_voices").respond(
        200, json={"voices": [], "next_offset": None}
    )
    deleted = respx.delete("https://api.test/v1/tts_voice").respond(
        200, json={"type": "voice_deleted", "voice_id": VOICE_ID}
    )
    invoke_json(
        [
            "audio",
            "tts-voices",
            "--provider",
            "elevenlabs",
            "--offset",
            "50",
            "--limit",
            "10",
        ],
        monkeypatch,
    )
    assert dict(catalog.calls[0].request.url.params) == {
        "provider": "elevenlabs",
        "offset": "50",
        "limit": "10",
    }
    assert catalog.calls[0].request.content == b""
    for args in (
        ["audio", "tts-delete", "--voice-id", VOICE_ID],
        [
            "run",
            "/v1/tts_voice",
            "--method",
            "DELETE",
            "--input",
            f"voice_id={VOICE_ID}",
        ],
    ):
        assert invoke_json(args, monkeypatch) == {
            "type": "voice_deleted",
            "voice_id": VOICE_ID,
        }
    for call in deleted.calls:
        assert dict(call.request.url.params) == {"voice_id": VOICE_ID}
        assert call.request.content == b""


@pytest.mark.parametrize(
    "args",
    [
        ["audio", "tts-create", "--model", "eleven_v3", "--text", "Hello"],
        [
            "audio",
            "tts-create",
            "--model",
            "eleven_flash_v2",
            "--voice-id",
            VOICE_ID,
            "--text",
            "Hello",
        ],
        [
            "audio",
            "tts-create",
            "--model",
            "eleven_v3",
            "--voice-id",
            VOICE_ID,
            "--speaker",
            "Ryan",
            "--text",
            "Hello",
        ],
        [
            "audio",
            "tts-create",
            "--model",
            "qwen3",
            "--voice-id",
            VOICE_ID,
            "--text",
            "Hello",
        ],
        ["audio", "tts-clone", "--text", "Hello"],
        [
            "audio",
            "tts-clone",
            "--audio",
            "https://cdn.test/sample.mp3",
            "--voice-id",
            VOICE_ID,
            "--text",
            "Hello",
        ],
        [
            "audio",
            "tts-clone",
            "--model",
            "eleven_v3",
            "--audio",
            "https://cdn.test/sample.mp3",
            "--text",
            "Hello",
        ],
        [
            "audio",
            "tts-design",
            "--model",
            "eleven_ttv_v3",
            "--text",
            "я" * 100,
            "--prompt",
            "short",
        ],
        [
            "audio",
            "tts-design",
            "--model",
            "eleven_ttv_v3",
            "--text",
            "я" * 100,
            "--prompt",
            "A calm, deep narrator voice",
            "--seed",
            "0",
        ],
        [
            "audio",
            "tts-voice",
            "--name",
            "Narrator",
            "--preview-id",
            VOICE_ID,
            "--provider",
            "labs",
        ],
        [
            "audio",
            "tts-voice",
            "--name",
            "Narrator",
            "--audio",
            "https://cdn.test/a.wav",
            "--audio",
            "https://cdn.test/b.wav",
        ],
        ["audio", "tts-delete", "--voice-id", "invalid"],
        ["audio", "tts-voices", "--limit", "101"],
        [
            "run",
            "/v1/tts_create",
            "--input",
            "model=eleven_v3",
            "--input",
            f"voice_id={VOICE_ID}",
            "--input",
            "text=Hello",
            "--input",
            "seed=0",
        ],
        ["run", "/v1/tts_create", "--input", "model=[]", "--input", "text=Hello"],
    ],
)
@respx.mock
def test_invalid_tts_requests_fail_before_http(args, monkeypatch):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    result = runner.invoke(
        app, ["--base-url", "https://api.test", "-j", "--no-wait", *args]
    )
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert len(respx.calls) == 0


@respx.mock
def test_tts_design_downloads_all_previews_after_success(monkeypatch, make_temp_dir):
    monkeypatch.setenv("EVERYPIXEL_CLIENT_ID", "id")
    monkeypatch.setenv("EVERYPIXEL_CLIENT_SECRET", "secret")
    folder = make_temp_dir("tts-design-download")
    mock_async_post("/v1/tts_design")
    status = respx.get("https://api.test/v1/status").mock(
        side_effect=[
            httpx.Response(200, json={"task_id": "abc", "status": "PROCESSING"}),
            httpx.Response(
                200,
                json={
                    "task_id": "abc",
                    "status": "SUCCESS",
                    "result": {
                        "type": "voice_design",
                        "text": "Preview text",
                        "previews": [
                            {
                                "preview_id": VOICE_ID,
                                "audio_url": "https://cdn.test/preview-a",
                            },
                            {
                                "preview_id": VOICE_ID,
                                "audio_url": "https://cdn.test/preview-b",
                            },
                        ],
                    },
                },
            ),
        ]
    )
    downloads = [
        respx.get(f"https://cdn.test/preview-{letter}").respond(200, content=b"audio")
        for letter in "ab"
    ]
    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "-j",
            "--no-wait",
            "--poll-interval",
            "0.01",
            "audio",
            "tts-design",
            "--text",
            "Hello",
            "--download",
            str(folder),
        ],
    )
    assert result.exit_code == 0, result.output
    assert status.call_count == 2
    assert all(route.call_count == 1 for route in downloads)
    assert len(list(folder.glob("*.mp3"))) == 2
    assert [call.request.url.host for call in respx.calls] == ["api.test"] * 3 + [
        "cdn.test"
    ] * 2


@respx.mock
def test_account_balance(monkeypatch):
    expected = {"balance": 12.35, "currency": "USD", "email": "owner@example.com"}
    route = respx.get("https://api.test/v1/account/balance").respond(200, json=expected)
    assert invoke_json(["balance"], monkeypatch) == expected
    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"].startswith("Basic ")
    assert not route.calls[0].request.url.query


@pytest.mark.parametrize(
    "args,path",
    [
        (["image", "generate", "a lake", "--model", "krea2"], "image_generate"),
        (["video", "generate", "a lake"], "video_generate"),
        (["audio", "tts-create", "--text", "Hello"], "tts_create"),
        (["run", "image_generate", "--input", "prompt=a lake"], "image_generate"),
        (["run", "/v1/image_generate", "--input", "prompt=a lake"], "image_generate"),
    ],
)
@respx.mock
def test_estimate_cost_is_query_only_without_task_or_download(
    args, path, monkeypatch, make_temp_dir
):
    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    expected = {"estimated_cost": 0.0123, "currency": "USD"}
    route = respx.post(f"https://api.test/v1/{path}").respond(200, json=expected)
    directory = make_temp_dir("cost-estimate")
    assert (
        invoke_json(
            [*args, "--estimate-cost", "--wait", "--download", str(directory)],
            monkeypatch,
        )
        == expected
    )
    assert route.call_count == 1
    request = route.calls[0].request
    assert dict(request.url.params) == {"estimate_cost": "1"}
    assert "estimate_cost" not in request_json(route)
    assert list(directory.iterdir()) == []


@respx.mock
def test_generic_estimate_cost_dry_run_and_unsupported_endpoint(monkeypatch):
    route = respx.post("https://api.test/v1/chat/completions").respond(200, json={})
    preview = invoke_json(
        [
            "run",
            "/v1/image_generate",
            "--input",
            "prompt=cat",
            "--estimate-cost",
            "--dry-run",
        ],
        monkeypatch,
    )
    assert preview["params"] == {"estimate_cost": 1}
    assert "estimate_cost" not in preview["body"]
    result = runner.invoke(
        app,
        [
            "--base-url",
            "https://api.test",
            "-j",
            "run",
            "/v1/chat/completions",
            "--input",
            'messages=[{"role":"user","content":"hello"}]',
            "--estimate-cost",
        ],
    )
    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not route.called


@pytest.mark.parametrize(
    "operation,format_",
    [
        (operation, format_)
        for operation in ("generate", "edit")
        for format_ in ("png", "jpeg", "webp", "gif", "svg")
        if (operation, format_) != ("edit", "svg")
    ],
)
@respx.mock
def test_gpt26_output_controls_and_downloads(
    operation, format_, monkeypatch, make_temp_dir
):
    route = mock_async_post(f"/v1/image_{operation}")
    status = respx.get("https://api.test/v1/status").mock(
        side_effect=[
            httpx.Response(200, json={"task_id": "abc", "status": "PROCESSING"}),
            httpx.Response(
                200,
                json={
                    "task_id": "abc",
                    "status": "SUCCESS",
                    "result": "https://cdn.test/result",
                },
            ),
        ]
    )
    respx.get("https://cdn.test/result").respond(200, content=b"output")
    directory = make_temp_dir(f"gpt26-{operation}-{format_}")
    options = ["--output-format", format_, "--complexity", "low", "--quality", "max"]
    if operation == "edit":
        options += ["--image", str(FIXTURES / "sample.png")]
    if format_ in {"jpeg", "webp"}:
        options += ["--output-compression", "0"]
    if format_ == "gif":
        options += ["--frame-count", "2", "--frame-duration-ms", "20"]
    invoke_json(
        [
            "--poll-interval",
            "0.01",
            "image",
            operation,
            "a lake",
            "--model",
            "gpt-image-2.6-sunburst",
            *options,
            "--download",
            str(directory),
        ],
        monkeypatch,
    )
    body = request_json(route)
    assert body["output_format"] == format_
    assert body["complexity"] == "low"
    assert body["quality"] == "max"
    if operation == "edit":
        assert body["image_urls"][0].startswith("data:image/png;base64,")
    if format_ == "gif":
        assert "image_size" not in body and "resolution" not in body
        assert body["frame_count"] == 2 and body["frame_duration_ms"] == 20
    if format_ in {"jpeg", "webp"}:
        assert body["output_compression"] == 0
    assert status.call_count == 2
    assert len(list(directory.glob(f"*.{format_}"))) == 1
    # Generic requests preserve forward-compatible fields and the same format controls.
    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    payload = {**body, "future_option": False}
    items = [
        part
        for key, value in payload.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    invoke_json(["run", f"/v1/image_{operation}", *items], monkeypatch)
    assert json.loads(route.calls[-1].request.content) == payload


@pytest.mark.parametrize(
    "operation,fields",
    [
        ("generate", {"output_format": "gif", "resolution": "1k"}),
        ("edit", {"output_format": "gif", "size": "square"}),
        ("edit", {"output_format": "svg"}),
        ("generate", {"output_format": "png", "output_compression": "50"}),
        ("generate", {"frame_count": "2"}),
        ("edit", {"output_format": "gif", "frame_count": "17"}),
        ("generate", {"output_format": "gif", "frame_duration_ms": "19"}),
        ("generate", {"model": "gpt-image-2.5-sunburst", "output_format": "png"}),
        ("edit", {"model": "flux2", "complexity": "high"}),
        ("generate", {"image": "https://img.test/source.png"}),
        ("edit", {"megapixel_ratio": "1"}),
    ],
)
@respx.mock
def test_gpt26_invalid_options_fail_before_http(operation, fields):
    model = fields.get("model", "gpt-image-2.6-sunburst")
    options = [
        part
        for key, value in fields.items()
        if key != "model"
        for part in (f"--{key.replace('_', '-')}", value)
    ]
    if operation == "edit":
        options += ["--image", "https://img.test/source.png"]
    result = runner.invoke(
        app, ["-j", "image", operation, "a lake", "--model", model, *options]
    )
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not respx.calls


@pytest.mark.parametrize("speech", ["audio", "text"])
@respx.mock
def test_heygen_avatar_payload(speech, monkeypatch):
    route = mock_async_post("/v1/image_lipsync")
    options = (
        ["--audio", str(FIXTURES / "result-2.mp3")]
        if speech == "audio"
        else ["--text", "Hello", "--voice-id", "voice-1"]
    )
    invoke_json(
        [
            "lipsync",
            "image",
            "--model",
            "heygen-avatar-4",
            "--image",
            str(FIXTURES / "sample.png"),
            "--expressiveness",
            "high",
            "--aspect-ratio",
            "9:16",
            *options,
        ],
        monkeypatch,
    )
    body = request_json(route)
    assert body["image_url"].startswith("data:image/png;base64,")
    assert body["resolution"] == "1080p"
    assert body["expressiveness"] == "high" and body["aspect_ratio"] == "9:16"
    assert "seed" not in body
    if speech == "audio":
        assert body["audio_url"].startswith("data:audio/")
        assert "text" not in body and "voice_id" not in body
    else:
        assert body["text"] == "Hello" and body["voice_id"] == "voice-1"
        assert "audio_url" not in body


@pytest.mark.parametrize("model", ["heygen-speed", "heygen-precision"])
@respx.mock
def test_heygen_video_and_translation(model, monkeypatch):
    lipsync = mock_async_post("/v1/video_lipsync")
    invoke_json(
        [
            "lipsync",
            "video",
            "--model",
            model,
            "--video",
            str(FIXTURES / "result-1.mp4"),
            "--audio",
            str(FIXTURES / "result-2.mp3"),
        ],
        monkeypatch,
    )
    assert request_json(lipsync)["model"] == model
    assert request_json(lipsync)["video_url"].startswith("data:video/")
    route = respx.post(
        "https://api.test/v1/video_translate", params={"estimate_cost": "1"}
    ).respond(200, json={"estimated_cost": 0.1, "currency": "USD"})
    invoke_json(
        [
            "video",
            "translate",
            "--model",
            model,
            "--video",
            str(FIXTURES / "result-1.mp4"),
            "--output-language",
            " Spanish ",
            "--estimate-cost",
            "--wait",
        ],
        monkeypatch,
    )
    assert request_json(route)["output_language"] == "Spanish"
    assert request_json(route)["video_url"].startswith("data:video/")
    assert request_json(route)["model"] == model


@pytest.mark.parametrize(
    "command,path,params",
    [
        (
            [
                "lipsync",
                "heygen-voices",
                "--language",
                "English",
                "--limit",
                "2",
                "--token",
                "next",
            ],
            "heygen/voices",
            {"language": "English", "limit": "2", "token": "next"},
        ),
        (["video", "translation-languages"], "video_translate/languages", {}),
    ],
)
@respx.mock
def test_heygen_catalogs(command, path, params, monkeypatch):
    route = respx.get(f"https://api.test/v1/{path}", params=params).respond(
        200, json={"data": ["entry"]}
    )
    assert invoke_json(command, monkeypatch) == {"data": ["entry"]}
    assert route.call_count == 1


@pytest.mark.parametrize(
    "command",
    [
        [
            "lipsync",
            "image",
            "--model",
            "heygen-avatar-6",
            "--image",
            "https://img.test/a.png",
        ],
        [
            "lipsync",
            "image",
            "--model",
            "heygen-avatar-4",
            "--image",
            "https://img.test/a.png",
        ],
        [
            "lipsync",
            "image",
            "--model",
            "heygen-avatar-4",
            "--image",
            "https://img.test/a.png",
            "--text",
            "Hello",
        ],
        [
            "lipsync",
            "image",
            "--model",
            "heygen-avatar-4",
            "--image",
            "https://img.test/a.png",
            "--audio",
            "https://cdn.test/a.mp3",
            "--text",
            "Hello",
            "--voice-id",
            "v",
        ],
        [
            "lipsync",
            "image",
            "--image",
            "https://img.test/a.png",
            "--audio",
            "https://cdn.test/a.mp3",
            "--expressiveness",
            "high",
        ],
        [
            "lipsync",
            "image",
            "--model",
            "heygen-avatar-4",
            "--image",
            "https://img.test/a.png",
            "--audio",
            "https://cdn.test/a.mp3",
            "--seed",
            "0",
        ],
        [
            "video",
            "translate",
            "--video",
            "https://cdn.test/a.mp4",
            "--output-language",
            " ",
        ],
        ["lipsync", "heygen-voices", "--limit", "101"],
    ],
)
@respx.mock
def test_heygen_invalid_options_fail_before_http(command):
    result = runner.invoke(app, ["-j", *command])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not respx.calls


@pytest.mark.parametrize(
    "command",
    [
        [
            "image",
            "edit",
            "x",
            "--image",
            "https://img.test/a.png",
            "--model",
            "qwen",
            "--resolution",
            "1k",
        ],
        [
            "image",
            "edit",
            "x",
            "--image",
            "https://img.test/a.png",
            "--model",
            "gpt-image-2",
            "--megapixel-ratio",
            "1",
        ],
        [
            "image",
            "generate",
            "x",
            "--model",
            "grok",
            "--image",
            "https://img.test/a.png",
        ],
        [
            "image",
            "generate",
            "x",
            "--model",
            "gemini-3-pro",
            "--lora-url",
            "https://cdn.test/a.safetensors",
        ],
        ["image", "generate", "x", "--model", "krea2", "--quality", "high"],
        ["image", "generate", "x", "--model", "krea2", "--resolution", "3k"],
    ],
)
@respx.mock
def test_image_provider_options_fail_before_http(command):
    result = runner.invoke(app, ["-j", *command])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not respx.calls


@respx.mock
def test_omni12_generation_with_expanded_limits(monkeypatch):
    route = mock_async_post("/v1/video_generate")
    references = ["https://img.test/reference.png"] * 6
    invoke_json(
        [
            "video",
            "generate",
            "a flowing scene",
            "--model",
            "gemini-omni-1.2-flash",
            "--duration",
            "15",
            *[
                part
                for reference in references
                for part in ("--reference-image", reference)
            ],
        ],
        monkeypatch,
    )
    body = request_json(route)
    assert body["model"] == "gemini-omni-1.2-flash"
    assert body["duration"] == 15
    assert body["reference_image_urls"] == references


@pytest.mark.parametrize("model", ["heygen-avatar-6", "heygen-avatar-6-turbo"])
@pytest.mark.parametrize("resolution,motion", [(None, None), ("2k", "less")])
@respx.mock
def test_heygen_avatar6_payload(model, resolution, motion, monkeypatch):
    route = mock_async_post("/v1/image_lipsync")
    options = []
    if resolution is not None:
        options += ["--resolution", resolution]
    if motion is not None:
        options += ["--expressiveness", motion]
    invoke_json(
        [
            "lipsync",
            "image",
            "--model",
            model,
            "--image",
            str(FIXTURES / "sample.png"),
            "--audio",
            str(FIXTURES / "result-2.mp3"),
            "--prompt",
            "A subtle smile",
            "--callback-url",
            "https://hooks.test/callback",
            *options,
        ],
        monkeypatch,
    )
    body = request_json(route)
    assert body == {
        "model": model,
        "image_url": body["image_url"],
        "audio_url": body["audio_url"],
        "resolution": resolution or "1080p",
        "motion_expressiveness": motion or "default",
        "prompt": "A subtle smile",
        "callback_url": "https://hooks.test/callback",
    }
    assert body["image_url"].startswith("data:image/png;base64,")
    assert body["audio_url"].startswith("data:audio/")
    respx.get("https://api.test/v1/openapi.json").respond(200, json=bundled_schema())
    items = [
        part
        for key, value in body.items()
        for part in ("--input", f"{key}={json.dumps(value)}")
    ]
    for endpoint in ("image_lipsync", "/v1/image_lipsync"):
        invoke_json(["run", endpoint, *items], monkeypatch)
        assert json.loads(route.calls[-1].request.content) == body


@pytest.mark.parametrize(
    "model,options",
    [
        ("heygen-avatar-6", ["--text", "Hello", "--voice-id", "voice"]),
        ("heygen-avatar-6", ["--resolution", "720p"]),
        ("heygen-avatar-6", ["--expressiveness", "low"]),
        ("heygen-avatar-6", ["--aspect-ratio", "auto"]),
        ("heygen-avatar-6", ["--prompt", "x" * 1201]),
        ("heygen-avatar-6", ["--expressiveness", "high"]),
        ("heygen-avatar-4", ["--expressiveness", "less"]),
        ("inftalk", ["--expressiveness", "less"]),
    ],
)
@respx.mock
def test_heygen_avatar6_rejects_incompatible_options(model, options):
    result = runner.invoke(
        app,
        [
            "-j",
            "lipsync",
            "image",
            "--model",
            model,
            "--image",
            "https://img.test/a.png",
            "--audio",
            "https://cdn.test/a.mp3",
            *options,
        ],
    )
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]["code"] == "validation_error"
    assert result.stderr == ""
    assert not respx.calls
