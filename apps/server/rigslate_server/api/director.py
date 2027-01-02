"""REST endpoints for Director starter templates and local cinema prompt polishing."""

from __future__ import annotations

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from rigslate_server.director.prompt_enhancer import (
    STARTER_TEMPLATES,
    StarterTemplate,
    polish_cinema_prompt,
)
from rigslate_server.schemas import VisualStyle

router = APIRouter(prefix="/api/v1/director", tags=["director"])


class StarterTemplatesResponse(BaseModel):
    """Response payload listing built-in one-click Director starter templates."""

    templates: list[StarterTemplate]


class PromptPolishRequest(BaseModel):
    """Request payload for deterministic local cinema prompt polishing."""

    prompt: str = Field(min_length=1, max_length=2000)
    visual_style: VisualStyle = "live_action_realism"
    camera_preset_id: str | None = Field(default=None, max_length=64)
    include_atmosphere: bool = True


class PromptPolishResponse(BaseModel):
    """Structured response payload returned after polishing a cinema prompt."""

    original_prompt: str
    polished_prompt: str
    suggested_negative_prompt: str
    visual_style: VisualStyle
    added_cues: list[str] = Field(default_factory=list)


@router.get(
    "/templates",
    response_model=StarterTemplatesResponse,
    status_code=status.HTTP_200_OK,
)
async def get_director_templates() -> StarterTemplatesResponse:
    """Return built-in production starter templates for the Director studio."""
    return StarterTemplatesResponse(templates=list(STARTER_TEMPLATES))


@router.post(
    "/polish-prompt",
    response_model=PromptPolishResponse,
    status_code=status.HTTP_200_OK,
)
async def polish_prompt(payload: PromptPolishRequest) -> PromptPolishResponse:
    """Deterministically enhance a short plain prompt into a structured cinema prompt."""
    result = polish_cinema_prompt(
        prompt=payload.prompt,
        visual_style=payload.visual_style,
        camera_preset_id=payload.camera_preset_id,
        include_atmosphere=payload.include_atmosphere,
    )
    return PromptPolishResponse(
        original_prompt=result.original_prompt,
        polished_prompt=result.polished_prompt,
        suggested_negative_prompt=result.suggested_negative_prompt,
        visual_style=result.visual_style,
        added_cues=list(result.added_cues),
    )
