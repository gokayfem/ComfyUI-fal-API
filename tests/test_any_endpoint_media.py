"""Fal Any Endpoint / Fal Submit: connected media must reach a field that exists."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def any_mod(pack, monkeypatch):
    mod = importlib.import_module(f"{pack.__name__}.nodes.dynamic.any_endpoint")
    specs = {
        "x/plain": ["image_url"],
        "x/start": ["start_image_url", "end_image_url"],
        "x/list": ["image_urls"],
        "x/other": ["garment_image_url"],
        "x/av": [],
    }
    fake = {
        key: tuple({"name": n, "media_kind": "image"} for n in names) + ({"name": "prompt"},)
        for key, names in specs.items()
    }
    fake["x/av"] += ({"name": "video_urls", "media_kind": "video"},)
    monkeypatch.setattr(mod, "_registry_inputs", lambda: fake)
    uploads: list = []

    def upload(value):
        uploads.append(value)
        return f"https://f/{value}"

    monkeypatch.setattr(mod.ImageUtils, "upload_image", upload)
    monkeypatch.setattr(mod.MediaUtils, "upload_video", upload)
    monkeypatch.setattr(mod.MediaUtils, "upload_audio", upload)
    monkeypatch.setattr(mod, "uploads", uploads, raising=False)
    return mod


@pytest.mark.parametrize(
    ("endpoint", "media", "expected"),
    [
        ("x/plain", {"image": "a"}, {"image_url": "https://f/a"}),
        ("x/start", {"image": "a"}, {"start_image_url": "https://f/a"}),
        ("x/list", {"image": "a"}, {"image_urls": ["https://f/a"]}),
        ("x/av", {"video": "v"}, {"video_urls": ["https://f/v"]}),
        # Not in the registry: unchanged behaviour.
        ("brand/new", {"image": "a"}, {"image_url": "https://f/a"}),
        # Two images on a list endpoint already worked: unchanged payload.
        (
            "x/list",
            {"image": "a", "image_2": "b"},
            {"image_url": "https://f/a", "image_urls": ["https://f/a", "https://f/b"]},
        ),
    ],
)
def test_media_goes_to_an_existing_field(any_mod, endpoint, media, expected):
    assert any_mod.build_overlay_arguments(endpoint, "{}", **media) == expected


@pytest.mark.parametrize(
    ("endpoint", "media", "message"),
    [
        ("x/other", {"image": "a"}, "garment_image_url"),
        ("x/start", {"image": "a", "image_2": "b"}, "end_image_url"),
        ("x/plain", {"audio": "s"}, "no audio input"),
    ],
)
def test_unplaceable_media_raises_before_upload(any_mod, errors_mod, endpoint, media, message):
    with pytest.raises(errors_mod.FalApiError, match=message):
        any_mod.build_overlay_arguments(endpoint, "{}", **media)
    assert any_mod.uploads == []


def test_json_only_call_is_untouched(any_mod):
    args = any_mod.build_overlay_arguments("x/other", '{"garment_image_url": "u"}')
    assert args == {"garment_image_url": "u"}


def test_fal_submit_default_endpoint_receives_connected_image(pack, monkeypatch):
    """Shipped registry: the node's own default endpoint takes start_image_url."""
    mod = importlib.import_module(f"{pack.__name__}.nodes.dynamic.any_endpoint")
    submit = importlib.import_module(f"{pack.__name__}.nodes.platform_node").FalSubmit
    monkeypatch.setattr(mod.ImageUtils, "upload_image", lambda _value: "https://f/a")
    endpoint = submit.INPUT_TYPES()["required"]["endpoint_id"][1]["default"]
    args = mod.build_overlay_arguments(endpoint, "{}", image="a")
    assert args == {"start_image_url": "https://f/a"}
