"""Generic node that calls any fal.ai endpoint by id with free-form JSON arguments."""

from __future__ import annotations

import asyncio
import json
from functools import lru_cache
from typing import Any

from ..fal_utils import (
    ApiHandler,
    FalApiError,
    ImageUtils,
    MediaUtils,
    ResultProcessor,
    logger,
)
from .factory import _ASYNC_CAPABLE, stable_hash
from .outputs import find_url

ANY_ENDPOINT_KEY = "FalAnyEndpoint_fal"
ANY_ENDPOINT_DISPLAY_NAME = "Fal Any Endpoint (fal)"

# Where a connected input goes when the endpoint lacks the default field, in
# order of preference. Names ending in "_urls" take a list.
_ALTERNATIVE_FIELDS = {
    "image": ("start_image_url", "first_image_url", "image_urls", "reference_image_urls"),
    "video": ("video_urls",),
    "audio": ("audio_urls",),
}


def _validated_endpoint(endpoint_id: str) -> str:
    endpoint = (endpoint_id or "").strip()
    if not endpoint:
        raise FalApiError("(any endpoint)", "endpoint_id is required")
    return endpoint


def _parse_arguments_json(endpoint_id: str, arguments_json: str) -> dict[str, Any]:
    text = (arguments_json or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError as err:
        raise FalApiError(endpoint_id, f"Invalid JSON in 'arguments_json': {err}") from err
    if not isinstance(parsed, dict):
        raise FalApiError(endpoint_id, "'arguments_json' must be a JSON object")
    return parsed


def _media_overlay(
    image: Any, image_2: Any, video: Any, audio: Any, seed: int
) -> dict[str, Any]:
    overlay: dict[str, Any] = {}
    if image is not None:
        first_url = ImageUtils.upload_image(image)
        overlay = {**overlay, "image_url": first_url}
        if image_2 is not None:
            second_url = ImageUtils.upload_image(image_2)
            overlay = {**overlay, "image_urls": [first_url, second_url]}
    if video is not None:
        overlay = {**overlay, "video_url": MediaUtils.upload_video(video)}
    if audio is not None:
        overlay = {**overlay, "audio_url": MediaUtils.upload_audio(audio)}
    if int(seed) != -1:
        overlay = {**overlay, "seed": int(seed)}
    return overlay


@lru_cache(maxsize=1)
def _registry_inputs() -> dict[str, tuple[dict[str, Any], ...]]:
    """{endpoint_id: input specs} from the model registry snapshot."""
    # Imported lazily: registry_loader imports this module.
    from .registry_loader import _read_models

    return {
        str(model["endpoint_id"]): tuple(model.get("inputs") or ())
        for model in _read_models()
        if model.get("endpoint_id")
    }


def _plan_media_fields(endpoint_id: str, connected: dict[str, bool]) -> dict[str, str]:
    """Pick the field for connected media the endpoint's default names miss.

    Returns {input name: alternative field}; inputs whose default field exists
    are left out. Raises when an input fits no field: depending on the endpoint,
    sending it anyway is either a 422 or a billed run that ignored the media.
    Endpoints that are not in the registry are never checked.
    """
    specs = _registry_inputs().get(endpoint_id)
    if not specs:
        return {}
    accepted = {str(spec.get("name")) for spec in specs}
    plan: dict[str, str] = {}
    for name in ("image", "image_2", "video", "audio"):
        if not connected.get(name):
            continue
        if name == "image_2":
            defaults = {"image_urls"}
        elif name == "image" and connected.get("image_2"):
            defaults = {"image_url", "image_urls"}
        else:
            defaults = {f"{name}_url"}
        if accepted & defaults:
            continue
        field = next((f for f in _ALTERNATIVE_FIELDS.get(name, ()) if f in accepted), None)
        if field is None:
            kind = "image" if name == "image_2" else name
            fields = [str(s.get("name")) for s in specs if s.get("media_kind") == kind]
            raise FalApiError(
                endpoint_id,
                f"The connected '{name}' has no matching field on this endpoint. "
                + (
                    f"Its {kind} fields are: {', '.join(fields)}. Set one in "
                    f"'arguments_json' and disconnect '{name}'."
                    if fields
                    else f"It takes no {kind} input, so disconnect '{name}'."
                ),
            )
        plan[name] = field
    return plan


def _apply_media_plan(overlay: dict[str, Any], plan: dict[str, str]) -> dict[str, Any]:
    """Move uploaded URLs from their default fields to the planned ones."""
    for name, field in plan.items():
        url = overlay[f"{name}_url"]
        overlay = {key: value for key, value in overlay.items() if key != f"{name}_url"}
        overlay[field] = [url] if field.endswith("_urls") else url
    return overlay


def build_overlay_arguments(
    endpoint_id: str,
    arguments_json: str,
    image: Any = None,
    image_2: Any = None,
    video: Any = None,
    audio: Any = None,
    seed: int = -1,
) -> dict[str, Any]:
    """Merge free-form JSON arguments with uploaded media inputs and seed.

    Connected media inputs win over matching keys in the JSON
    (image_url, image_urls, video_url, audio_url, seed). When the registry shows
    the endpoint names its media fields differently, they go there instead.
    """
    parsed = _parse_arguments_json(endpoint_id, arguments_json)
    connected = {
        "image": image is not None,
        "image_2": image is not None and image_2 is not None,
        "video": video is not None,
        "audio": audio is not None,
    }
    plan = _plan_media_fields(endpoint_id, connected)  # before paying for uploads
    overlay = _apply_media_plan(_media_overlay(image, image_2, video, audio, seed), plan)
    return {**parsed, **overlay}


def _extract_images(result: dict[str, Any]) -> Any | None:
    try:
        images = result.get("images")
        if isinstance(images, list) and images:
            return ResultProcessor.process_image_result(result)[0]
        if isinstance(result.get("image"), dict):
            return ResultProcessor.process_single_image_result(result)[0]
    except Exception as err:
        logger.debug("FalAnyEndpoint: could not extract images: %s", err)
    return None


def _extract_video(result: dict[str, Any]) -> Any | None:
    try:
        url = find_url(result.get("video"))
        if url is not None:
            return MediaUtils.video_from_url(url)
    except Exception as err:
        logger.debug("FalAnyEndpoint: could not extract video: %s", err)
    return None


def _extract_audio(result: dict[str, Any]) -> Any | None:
    try:
        url = find_url(result.get("audio"))
        if url is not None:
            return MediaUtils.audio_from_url(url)
    except Exception as err:
        logger.debug("FalAnyEndpoint: could not extract audio: %s", err)
    return None


def extract_flexible_outputs(result: dict[str, Any]) -> tuple[Any, Any, Any, str]:
    """Opportunistically extract (images, video, audio, raw json) from a result.

    Each media slot is None when the result has no matching content; the raw
    result is always available as a JSON string in the last slot.
    """
    return (
        _extract_images(result),
        _extract_video(result),
        _extract_audio(result),
        json.dumps(result, default=str),
    )


class FalAnyEndpoint:
    """Call any fal.ai endpoint with raw JSON arguments plus optional media inputs."""

    RETURN_TYPES = ("IMAGE", "VIDEO", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "video", "audio", "result_json")
    FUNCTION = "run"
    CATEGORY = "FAL/Models"
    DESCRIPTION = (
        "Call any fal.ai endpoint by id. Provide arguments as a JSON object; "
        "connected media inputs are uploaded and override matching keys "
        "(image_url, image_urls, video_url, audio_url, seed) in the JSON. "
        "Outputs are extracted opportunistically; the raw result is always "
        "available as JSON."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "endpoint_id": (
                    "STRING",
                    {
                        "default": "fal-ai/flux/dev",
                        "tooltip": "fal endpoint id, e.g. fal-ai/flux/dev",
                    },
                ),
                "arguments_json": (
                    "STRING",
                    {
                        "default": "{}",
                        "multiline": True,
                        "tooltip": (
                            "JSON object of API arguments. Connected media inputs "
                            "and seed override matching keys here."
                        ),
                    },
                ),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Uploaded and sent as image_url, or as the endpoint's own image field (e.g. start_image_url)"}),
                "image_2": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Second image; when set together with 'image', both are "
                            "also sent as image_urls [url1, url2]"
                        )
                    },
                ),
                "video": ("VIDEO", {"tooltip": "Uploaded and sent as video_url"}),
                "audio": ("AUDIO", {"tooltip": "Uploaded and sent as audio_url"}),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 2**31 - 1,
                        "control_after_generate": True,
                        "tooltip": "-1 = omit seed; any other value is sent to the API",
                    },
                ),
                "force_rerun": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Bypass ComfyUI's cache and call the API again",
                    },
                ),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> Any:
        if kwargs.get("force_rerun"):
            return float("nan")
        return stable_hash(kwargs)

    def _run_sync(
        self,
        endpoint_id: str,
        arguments_json: str = "{}",
        image: Any = None,
        image_2: Any = None,
        video: Any = None,
        audio: Any = None,
        seed: int = -1,
        force_rerun: bool = False,
    ) -> tuple[Any, Any, Any, str]:
        endpoint = _validated_endpoint(endpoint_id)

        arguments = build_overlay_arguments(
            endpoint, arguments_json, image, image_2, video, audio, seed
        )

        result = ApiHandler.submit_and_get_result(
            endpoint, arguments, skip_cache=bool(force_rerun)
        )

        return extract_flexible_outputs(result)

    async def _run_async(
        self,
        endpoint_id: str,
        arguments_json: str = "{}",
        image: Any = None,
        image_2: Any = None,
        video: Any = None,
        audio: Any = None,
        seed: int = -1,
        force_rerun: bool = False,
    ) -> tuple[Any, Any, Any, str]:
        endpoint = _validated_endpoint(endpoint_id)

        # Media uploads (build_overlay_arguments) and result downloads
        # (extract_flexible_outputs) are blocking HTTP, so both run in worker
        # threads; the fal call awaits on the loop so other branches proceed.
        arguments = await asyncio.to_thread(
            build_overlay_arguments,
            endpoint,
            arguments_json,
            image,
            image_2,
            video,
            audio,
            seed,
        )

        result = await ApiHandler.submit_and_get_result_async(
            endpoint, arguments, skip_cache=bool(force_rerun)
        )

        return await asyncio.to_thread(extract_flexible_outputs, result)

    # On async-capable ComfyUI the executor awaits the coroutine, running
    # other graph branches concurrently; older ComfyUI gets the sync path.
    run = _run_async if _ASYNC_CAPABLE else _run_sync
