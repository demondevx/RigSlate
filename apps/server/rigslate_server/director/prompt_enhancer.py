"""Deterministic local cinema prompt enhancer and production starter templates."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from rigslate_server.errors import RequestValidationError
from rigslate_server.schemas import AspectRatio, AudioMode, VisualStyle

_WHITESPACE_RE = re.compile(r"\s+")
_VALID_VISUAL_STYLES: frozenset[str] = frozenset(
    {
        "live_action_realism",
        "anime_2d",
        "cgi_3d",
        "cartoon_stylized",
        "custom_raw",
    }
)
_HAS_EXPLICIT_LIGHTING_RE = re.compile(
    r"\b(?:golden\s+hour|sunset|sunrise|twilight|dusk|dawn|moonlight|sunlight|daylight|"
    r"overcast|backlit|rim\s+light|neon|candlelight|lantern|firelight|chiaroscuro|"
    r"spotlight|volumetric\s+light|lighting)\b",
    re.IGNORECASE,
)


class PromptPolishResult(BaseModel):
    """Structured result from the local cinema prompt enhancer."""

    model_config = ConfigDict(frozen=True)

    original_prompt: str
    polished_prompt: str
    suggested_negative_prompt: str
    visual_style: VisualStyle
    added_cues: list[str] = Field(default_factory=list)


class StarterTemplate(BaseModel):
    """One-click production starter template for the RigSlate Director studio."""

    model_config = ConfigDict(frozen=True)

    template_id: str
    title: str
    subtitle: str
    prompt: str
    visual_style: VisualStyle
    target_duration_sec: int
    aspect_ratio: AspectRatio
    audio_mode: AudioMode
    preset_id: str


STARTER_TEMPLATES: tuple[StarterTemplate, ...] = (
    StarterTemplate(
        template_id="dark_fantasy_dragon",
        title="Dark Fantasy Dragon",
        subtitle=(
            "Snowy northern forest, ancient red-leaved weirwood tree, direwolf banner, "
            "and colossal black dragon emerging through mist"
        ),
        prompt=(
            "Wide 35mm cinema shot of a snowy pine forest at overcast northern twilight, "
            "an ancient pale-barked weirwood tree with deep red leaves rising beside a "
            "frost-dusted direwolf banner snapping in the cold wind, as a colossal black "
            "dragon with jagged obsidian scales and sweeping leathery wings emerges slowly "
            "through rolling valley mist, drifting snowflakes catching cool rim light, "
            "natural optical depth of field."
        ),
        visual_style="live_action_realism",
        target_duration_sec=10,
        aspect_ratio="16:9",
        audio_mode="mmaudio",
        preset_id="dolly_push_in",
    ),
    StarterTemplate(
        template_id="mediterranean_coast",
        title="Mediterranean Coastline",
        subtitle="Golden-hour limestone cliffs, terraced harbor, and sailing boats on sunlit water",
        prompt=(
            "Expansive golden-hour 35mm cinema shot overlooking sunlit Mediterranean "
            "limestone cliffs and a terraced stone harbor lined with warm terracotta "
            "villas, white sailing boats gliding across deep turquoise water with soft "
            "wakes, low-angle amber sunlight shimmering on gentle waves, cypress trees "
            "swaying in the coastal breeze, warm sea haze across the distant horizon."
        ),
        visual_style="live_action_realism",
        target_duration_sec=30,
        aspect_ratio="16:9",
        audio_mode="mmaudio",
        preset_id="crane_up_reveal",
    ),
    StarterTemplate(
        template_id="anime_seaside_train",
        title="Anime Seaside Train",
        subtitle=(
            "Cel-shaded silver commuter train gliding across a turquoise ocean viaduct "
            "at twilight"
        ),
        prompt=(
            "Theatrical 2D cel-shaded anime film scene of a sleek silver commuter train "
            "crossing a turquoise ocean viaduct at twilight, warm glowing cabin windows "
            "reflecting across crisp hand-painted water ripples, towering coral and "
            "lavender evening clouds over the sea, wind-swept overhead wires and "
            "luminous coastal mist."
        ),
        visual_style="anime_2d",
        target_duration_sec=10,
        aspect_ratio="16:9",
        audio_mode="mmaudio",
        preset_id="truck_right",
    ),
)

_CAMERA_PRESET_CUES: dict[str, tuple[str, str]] = {
    "dolly_push_in": (
        "Dolly Push-In",
        "smooth forward dolly push-in drawing closer to the focal subject",
    ),
    "dolly_pull_out": (
        "Dolly Pull-Out",
        "steady backward dolly pull-out expanding to unveil the wider environment",
    ),
    "crash_zoom_in": (
        "Crash Zoom In",
        "rapid optical crash zoom punching directly into the central subject",
    ),
    "vertigo_dolly_zoom": (
        "Dolly Zoom (Vertigo)",
        "dramatic vertigo dolly zoom compressing the background behind a locked subject",
    ),
    "truck_left": (
        "Lateral Track Left",
        "smooth lateral slider track gliding left with clean foreground parallax",
    ),
    "truck_right": (
        "Lateral Track Right",
        "smooth lateral slider track gliding right with clean foreground parallax",
    ),
    "pan_left": (
        "Tripod Pan Left",
        "fluid-head tripod pan sweeping smoothly left across a level horizon",
    ),
    "pan_right": (
        "Tripod Pan Right",
        "fluid-head tripod pan sweeping smoothly right across a level horizon",
    ),
    "orbit_cw_180": (
        "Half Orbit Clockwise",
        "curved clockwise half-orbit sweeping around the subject at steady focal distance",
    ),
    "orbit_ccw_180": (
        "Half Orbit Counter-CW",
        "curved counter-clockwise half-orbit sweeping around the subject at steady focal distance",
    ),
    "orbit_360_hero": (
        "360 Hero Orbit",
        "continuous 360-degree hero orbit circling smoothly around the centered subject",
    ),
    "low_arc_reveal": (
        "Low-Angle Arc",
        "low-angle rising camera arc elevating upward to accentuate vertical scale",
    ),
    "crane_up_reveal": (
        "Crane Up Reveal",
        "sweeping jib crane rising vertically upward to reveal the expansive landscape",
    ),
    "crane_down_land": (
        "Crane Down Descent",
        "elevated crane descent gliding smoothly downward to settle at eye level",
    ),
    "fpv_dive": (
        "FPV Drone Dive",
        "agile forward FPV aerial dive banking dynamically toward the scene",
    ),
    "overhead_godseye": (
        "Top-Down Pullback",
        "overhead top-down vertical pullback ascending straight above the scene",
    ),
    "locked_tripod": (
        "Locked Tripod",
        "locked-off stationary tripod framing isolating pure subject and ambient motion",
    ),
    "handheld_doc": (
        "Documentary Handheld",
        "intimate shoulder-rig handheld framing with subtle organic operator breathing",
    ),
    "snorricam_chest": (
        "Snorricam Body Rig",
        "body-mounted Snorricam framing locked on the subject while the background rushes past",
    ),
    "follow_behind": (
        "Over-Shoulder Follow",
        "gimbal-stabilized over-the-shoulder pursuit gliding steadily behind the subject",
    ),
    "whip_pan_right": (
        "Whip Pan Right",
        "high-velocity whip pan snapping rapidly right with directional motion streaks",
    ),
    "dutch_tilt_roll": (
        "Dutch Roll Tilt",
        "progressive Dutch-angle horizon roll heightening dramatic tension",
    ),
    "bullet_time_freeze": (
        "Bullet-Time Orbit",
        "high-shutter bullet-time orbit sweeping around suspended mid-action detail",
    ),
    "rack_focus_push": (
        "Slow Push + Rack Focus",
        "slow telephoto push-in with smooth shallow-focus rack shift onto the subject",
    ),
}

_NEGATIVE_PROMPTS_BY_STYLE: dict[VisualStyle, str] = {
    "live_action_realism": (
        "anime, 2d illustration, cel shaded, cartoon, 3d render, cgi, plastic skin, "
        "airbrushed, blurry, distorted anatomy, jittery camera, temporal flickering, "
        "overexposed, watermark, text, low quality, artifacts"
    ),
    "anime_2d": (
        "photorealistic photograph, live-action camera noise, 3d cgi plastic shading, "
        "muddy textures, deformed anatomy, blurry, jittery camera, temporal flickering, "
        "watermark, text, low quality, artifacts"
    ),
    "cgi_3d": (
        "flat 2d sketch, hand-drawn doodle, low-poly geometry, muddy textures, "
        "deformed proportions, blurry, jittery camera, temporal flickering, "
        "watermark, text, low quality, artifacts"
    ),
    "cartoon_stylized": (
        "photorealistic skin pores, live-action camera noise, muddy colors, "
        "cluttered detail, deformed proportions, blurry, jittery camera, "
        "temporal flickering, watermark, text, low quality, artifacts"
    ),
    "custom_raw": (
        "blurry, distorted, jittery camera, temporal flickering, overexposed, "
        "watermark, text, low quality, artifacts"
    ),
}


@dataclass(frozen=True, slots=True)
class _SceneMatcher:
    key: str
    pattern: re.Pattern[str]


_LIGHTING_MATCHERS: tuple[_SceneMatcher, ...] = (
    _SceneMatcher(
        "golden_hour",
        re.compile(r"\b(?:golden\s+hour|sunset|sunrise|dawn|sunlit|amber)\b", re.IGNORECASE),
    ),
    _SceneMatcher(
        "twilight",
        re.compile(r"\b(?:twilight|dusk|blue\s+hour|evening)\b", re.IGNORECASE),
    ),
    _SceneMatcher(
        "night_neon",
        re.compile(
            r"\b(?:neon|cyberpunk|night|midnight|moonlight|alley|streetlights)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "firelight",
        re.compile(
            r"\b(?:fire|flames?|torch|campfire|candle|lava|embers?|lantern|volcano)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "storm",
        re.compile(
            r"\b(?:storm|stormy|lightning|thunder|tempest|rain|rainy|downpour)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "winter",
        re.compile(
            r"\b(?:snow|snowy|blizzard|frost|ice|icy|glacier|winter|arctic|tundra)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "forest",
        re.compile(r"\b(?:forest|woods|woodland|jungle|canopy|grove|swamp|marsh)\b", re.IGNORECASE),
    ),
    _SceneMatcher(
        "coastal",
        re.compile(
            r"\b(?:ocean|sea|seaside|coast|coastal|harbor|beach|cliffs?|island|lake|river)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "interior",
        re.compile(
            r"\b(?:interior|indoor|room|hall|cathedral|temple|tavern|studio|cabin|corridor|lab)\b",
            re.IGNORECASE,
        ),
    ),
)

_MOTION_MATCHERS: tuple[_SceneMatcher, ...] = (
    _SceneMatcher(
        "flight",
        re.compile(
            r"\b(?:dragon|wyvern|bird|eagle|hawk|phoenix|griffin|wings?|flying|soaring|"
            r"gliding|helicopter|aircraft|jet|plane)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "water",
        re.compile(
            r"\b(?:ocean|sea|seaside|waves?|harbor|boats?|ships?|sailing|river|waterfall|"
            r"lake|coast|surf|rain)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "vehicle",
        re.compile(
            r"\b(?:train|locomotive|car|motorcycle|bike|truck|tram|subway|spaceship|rocket)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "winter_wind",
        re.compile(
            r"\b(?:snow|snowy|blizzard|frost|ice|winter|castle|mountain|peaks?|ridge)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "fire_embers",
        re.compile(
            r"\b(?:fire|flames?|embers?|lava|volcano|torch|forge|explosion)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "foliage_wind",
        re.compile(
            r"\b(?:forest|woods|trees?|meadow|field|grass|leaves|jungle|banner|flag)\b",
            re.IGNORECASE,
        ),
    ),
    _SceneMatcher(
        "character_action",
        re.compile(
            r"\b(?:warrior|knight|samurai|runner|dancer|woman|man|girl|boy|soldier|"
            r"traveler|rider|horse|wolf|hero)\b",
            re.IGNORECASE,
        ),
    ),
)

_LIGHTING_BY_STYLE: dict[VisualStyle, dict[str, tuple[str, str]]] = {
    "live_action_realism": {
        "golden_hour": (
            "golden-hour natural lighting",
            "Warm low-angle golden-hour sunlight casting long sculptural shadows, "
            "soft specular highlights, and authentic natural exposure roll-off.",
        ),
        "twilight": (
            "twilight natural lighting",
            "Cool ambient twilight skylight balanced with warm practical highlights "
            "and deep grounded shadow detail.",
        ),
        "night_neon": (
            "moody night practical lighting",
            "Moody practical night illumination with wet specular reflections, rich "
            "shadow contrast, and clean edge rim separation.",
        ),
        "firelight": (
            "flickering firelight illumination",
            "Dynamic warm firelight casting organic flickering amber reflections "
            "against cool ambient shadow fill.",
        ),
        "storm": (
            "dramatic storm lighting",
            "Brooding overcast storm skylight with silver cloud breaks, high-contrast "
            "rim light, and damp specular surface sheen.",
        ),
        "winter": (
            "overcast winter daylight",
            "Crisp overcast winter daylight with cool slate shadows, bright natural "
            "snow bounce, and subtle directional rim lighting.",
        ),
        "forest": (
            "dappled forest skylight",
            "Natural dappled daylight filtering softly through dense canopy with "
            "grounded shadow falloff and rich organic color fidelity.",
        ),
        "coastal": (
            "sunlit coastal lighting",
            "Crisp natural coastal sunlight shimmering across water reflections with "
            "open sky fill and clean highlight roll-off.",
        ),
        "interior": (
            "motivated interior lighting",
            "Motivated directional key lighting with soft bounced room fill, sculpted "
            "shadow gradients, and authentic practical highlights.",
        ),
        "default": (
            "natural 35mm cinema lighting",
            "Balanced directional natural lighting with authentic highlight roll-off, "
            "grounded shadow depth, and subtle rim separation.",
        ),
    },
    "anime_2d": {
        "golden_hour": (
            "luminous anime sunset lighting",
            "Radiant golden-hour anime lighting with crisp cel highlight bands, warm "
            "amber rim glow, and deep painted sky gradients.",
        ),
        "twilight": (
            "cel-shaded twilight lighting",
            "Luminous twilight animation lighting pairing pastel horizon gradients "
            "with glowing warm accents and crisp cel-shaded shadows.",
        ),
        "night_neon": (
            "vibrant anime night lighting",
            "High-contrast anime night illumination with glowing neon bloom, glossy "
            "painted reflections, and crisp cel rim highlights.",
        ),
        "firelight": (
            "dramatic anime ember lighting",
            "Vivid warm flame illumination with crisp orange-gold cel highlights "
            "carved against deep indigo shadows.",
        ),
        "storm": (
            "dramatic anime storm lighting",
            "Moody theatrical storm lighting with stark cel shadow shapes and bright "
            "electric sky highlights.",
        ),
        "winter": (
            "cel-shaded winter lighting",
            "Crisp anime winter light with luminous pale highlight planes, cool "
            "indigo shadow washes, and subtle silver rim glow.",
        ),
        "forest": (
            "dappled anime canopy lighting",
            "Sun-dappled theatrical anime lighting with painterly sunbeams and crisp "
            "layered leaf shadow shapes.",
        ),
        "coastal": (
            "luminous seaside anime lighting",
            "Bright expressive anime coastal lighting with sparkling cel water "
            "highlights and vivid azure sky bounce.",
        ),
        "interior": (
            "expressive anime interior lighting",
            "Motivated window-shaft anime lighting with warm bounce gradients and "
            "clean cel-shaded shadow boundaries.",
        ),
        "default": (
            "expressive cel-shaded lighting",
            "Expressive theatrical anime lighting with crisp cel highlight bands, "
            "rich color-tinted shadows, and clean rim separation.",
        ),
    },
    "cgi_3d": {
        "golden_hour": (
            "volumetric golden-hour CGI lighting",
            "Physically based low-angle golden-hour sun lighting with warm global "
            "illumination bounce and crisp specular rim highlights.",
        ),
        "twilight": (
            "volumetric twilight CGI lighting",
            "Soft twilight sky dome illumination balanced with warm practical lights "
            "and physically based reflective falloff.",
        ),
        "night_neon": (
            "volumetric night CGI lighting",
            "High-contrast volumetric night lighting with emissive reflections, wet "
            "micro-roughness speculars, and sculpted rim lights.",
        ),
        "firelight": (
            "physically based fire CGI lighting",
            "Dynamic warm emissive flame lighting casting physically accurate orange "
            "bounce light and crisp specular rim separation.",
        ),
        "storm": (
            "volumetric storm CGI lighting",
            "Dramatic storm-cloud area lighting with cool specular moisture sheen and "
            "volumetric light scatter.",
        ),
        "winter": (
            "volumetric winter CGI lighting",
            "Crisp winter key lighting with soft global illumination snow bounce, "
            "subsurface scatter, and defined specular rim highlights.",
        ),
        "forest": (
            "volumetric forest CGI lighting",
            "Volumetric dappled sun shafts piercing foliage with soft bounced forest "
            "illumination and realistic subsurface leaf translucency.",
        ),
        "coastal": (
            "physically based coastal CGI lighting",
            "Bright coastal daylight with realistic water caustics, specular sky "
            "reflections, and soft global illumination fill.",
        ),
        "interior": (
            "volumetric studio CGI lighting",
            "Motivated volumetric interior lighting with physically based global "
            "illumination bounce and sculpted rim highlights.",
        ),
        "default": (
            "volumetric CGI studio lighting",
            "Physically based volumetric key lighting with soft global illumination "
            "bounce and crisp sculpted rim highlights.",
        ),
    },
    "cartoon_stylized": {
        "golden_hour": (
            "warm stylized golden lighting",
            "Vibrant golden-hour stylized lighting with bold amber highlight shapes "
            "and playful warm-violet shadow contrast.",
        ),
        "twilight": (
            "stylized twilight palette lighting",
            "Rich stylized twilight illumination with crisp graphic highlight planes "
            "and glowing warm contrast accents.",
        ),
        "night_neon": (
            "bold stylized night lighting",
            "Punchy stylized night lighting with bright neon color bounce and sharp "
            "silhouette-defining rim accents.",
        ),
        "firelight": (
            "vivid stylized firelight",
            "Warm graphic firelight painting bold orange key shapes against rich "
            "deep shadow tones.",
        ),
        "storm": (
            "dramatic stylized storm lighting",
            "Bold dramatic storm lighting with sharp graphic contrast and lively "
            "electric highlight accents.",
        ),
        "winter": (
            "crisp stylized winter lighting",
            "Crisp stylized winter daylight with bright clean snow highlights and "
            "cohesive cool-blue shadow planes.",
        ),
        "forest": (
            "stylized forest sunbeam lighting",
            "Playful dappled stylized sunbeams breaking across clean graphic foliage "
            "shapes and vibrant color planes.",
        ),
        "coastal": (
            "bright stylized coastal lighting",
            "Sun-drenched stylized coastal light with crisp turquoise bounce and "
            "clean graphic wave highlights.",
        ),
        "interior": (
            "stylized motivated interior lighting",
            "Clean directional stylized lighting with expressive color bounce and "
            "readable graphic shadow planes.",
        ),
        "default": (
            "bold stylized directional lighting",
            "Expressive directional stylized lighting with clean graphic shadow "
            "planes and cohesive warm-cool color contrast.",
        ),
    },
}

_MOTION_BY_STYLE: dict[VisualStyle, dict[str, tuple[str, str]]] = {
    "live_action_realism": {
        "flight": (
            "natural flight & air physics",
            "Heavy rhythmic wingbeats displacing surrounding air, realistic weight "
            "and momentum, and subtle optical motion blur.",
        ),
        "water": (
            "natural water & wind physics",
            "Organic rolling surface ripples, wind-driven spray, and grounded "
            "buoyant movement with crisp shutter motion.",
        ),
        "vehicle": (
            "weighty vehicle motion physics",
            "Steady weighty forward momentum with realistic suspension micro-motion, "
            "ambient airflow, and natural shutter blur.",
        ),
        "winter_wind": (
            "winter snow & wind physics",
            "Drifting wind-carried snowflakes, swirling surface powder, and grounded "
            "environmental motion responding to biting gusts.",
        ),
        "fire_embers": (
            "fire & ember convection physics",
            "Rising glowing embers, swirling convective smoke plumes, and subtle heat "
            "shimmer moving with authentic physical turbulence.",
        ),
        "foliage_wind": (
            "organic wind & foliage physics",
            "Natural swaying branches, fluttering cloth or foliage, and continuous "
            "unforced environmental motion.",
        ),
        "character_action": (
            "grounded physical character motion",
            "Fluid natural posture, weighty physical stride, responsive fabric fold "
            "motion, and authentic inertia.",
        ),
        "default": (
            "natural physical motion",
            "Fluid weighty subject movement with authentic physical inertia, subtle "
            "ambient micro-motion, and natural cinema shutter blur.",
        ),
    },
    "anime_2d": {
        "flight": (
            "expressive anime flight motion",
            "Fluid key-framed wingbeat arcs, sweeping wind-trail streaks, and bold "
            "readable airborne silhouette motion.",
        ),
        "water": (
            "hand-animated water motion",
            "Shimmering animated wave crests, crisp rhythmic water ripples, and "
            "wind-swept coastal spray.",
        ),
        "vehicle": (
            "smooth anime tracking motion",
            "Crisp gliding momentum with rhythmic parallax streaks, gentle cabin "
            "sway, and lively trailing airflow.",
        ),
        "winter_wind": (
            "animated winter wind motion",
            "Drifting layered snow flurries, wind-swept capes or banners, and fluid "
            "atmospheric gusts across the frame.",
        ),
        "fire_embers": (
            "expressive anime flame motion",
            "Lively billowing flame tongues, rising glowing sparks, and crisp "
            "hand-animated smoke curls.",
        ),
        "foliage_wind": (
            "wind-swept anime foliage motion",
            "Graceful swaying leaves, fluttering fabric, and drifting sunlit petals "
            "or wind-carried dust.",
        ),
        "character_action": (
            "fluid anime character animation",
            "Expressive key-framed character motion with wind-swept hair and cloth "
            "follow-through and crisp silhouette clarity.",
        ),
        "default": (
            "fluid 2D animation motion",
            "Smooth expressive theatrical anime motion with graceful secondary "
            "follow-through and clean silhouette continuity.",
        ),
    },
    "cgi_3d": {
        "flight": (
            "simulated aerodynamic motion",
            "Physically simulated wingbeat aerodynamics, billowing air vortices, and "
            "weighty articulated mid-air motion.",
        ),
        "water": (
            "simulated fluid & ocean dynamics",
            "Physically simulated rolling waves, fine foam spray particles, and "
            "accurate buoyant surface interaction.",
        ),
        "vehicle": (
            "simulated mechanical motion",
            "Precision-weighted mechanical momentum with realistic suspension "
            "response and physically accurate motion blur.",
        ),
        "winter_wind": (
            "simulated snow particle physics",
            "Physically simulated swirling snow particles, responsive wind-blown "
            "powder, and cohesive atmospheric turbulence.",
        ),
        "fire_embers": (
            "simulated fire & smoke dynamics",
            "Volumetric fluid-simulated flames, turbulent rising smoke, and glowing "
            "floating ember particles.",
        ),
        "foliage_wind": (
            "simulated foliage & cloth physics",
            "Wind-driven foliage simulation, responsive fabric dynamics, and "
            "physically grounded environmental motion.",
        ),
        "character_action": (
            "articulated CGI character physics",
            "Weighty articulated character movement with physically simulated cloth, "
            "hair, and natural secondary follow-through.",
        ),
        "default": (
            "physically simulated CGI motion",
            "Weighty articulated movement with physically simulated secondary "
            "dynamics and smooth temporal continuity.",
        ),
    },
    "cartoon_stylized": {
        "flight": (
            "lively stylized flight arcs",
            "Energetic sweeping wingbeat arcs, playful wind ribbons, and dynamic "
            "silhouette motion.",
        ),
        "water": (
            "stylized rhythmic water motion",
            "Playful curling wave crests, crisp stylized splashes, and buoyant "
            "breezy motion.",
        ),
        "vehicle": (
            "energetic stylized motion",
            "Lively forward gliding energy with clean directional speed cues and "
            "expressive bouncy follow-through.",
        ),
        "winter_wind": (
            "swirling stylized snow motion",
            "Swirling graphic snow streaks, lively fluttering fabric, and breezy "
            "environmental rhythm.",
        ),
        "fire_embers": (
            "vibrant stylized flame motion",
            "Dancing graphic flame curls, rising golden sparks, and playful "
            "stylized smoke puffs.",
        ),
        "foliage_wind": (
            "breezy stylized foliage motion",
            "Lively swaying trees, fluttering leaves, and energetic wind-carried "
            "motion across the frame.",
        ),
        "character_action": (
            "expressive cartoon motion",
            "Lively squash-and-stretch character animation with snappy silhouettes "
            "and expressive secondary follow-through.",
        ),
        "default": (
            "expressive stylized motion",
            "Lively readable stylized movement with energetic arcs and clean "
            "secondary follow-through.",
        ),
    },
}

_ATMOSPHERE_BY_STYLE: dict[VisualStyle, dict[str, tuple[str, str]]] = {
    "live_action_realism": {
        "winter": (
            "winter mist atmospheric depth",
            "Layered atmospheric depth with rolling cold valley mist, fine airborne "
            "snow flurries, and crisp foreground-to-horizon separation.",
        ),
        "coastal": (
            "coastal sea-haze depth",
            "Expansive coastal atmospheric perspective with soft sunlit sea mist "
            "and layered headland depth fading into the horizon.",
        ),
        "forest": (
            "forest mist atmospheric depth",
            "Layered woodland atmospheric depth with low ground mist, soft volumetric "
            "light shafts, and deep foreground-to-background separation.",
        ),
        "night_neon": (
            "nocturnal haze atmospheric depth",
            "Moody nocturnal atmospheric haze catching distant practical light halos "
            "and reinforcing deep urban spatial perspective.",
        ),
        "storm": (
            "storm-haze atmospheric depth",
            "Dense windswept rain haze and layered storm clouds creating monumental "
            "depth across foreground and distant landmarks.",
        ),
        "firelight": (
            "smoke & ember atmospheric depth",
            "Drifting translucent smoke layers and floating sparks carving rich "
            "dimensional depth through the frame.",
        ),
        "golden_hour": (
            "golden-hour atmospheric depth",
            "Warm golden atmospheric haze softening distant ridges and building "
            "luminous foreground-to-horizon depth.",
        ),
        "twilight": (
            "twilight atmospheric depth",
            "Velvety twilight atmospheric perspective with drifting low mist and "
            "clean tonal separation across distant layers.",
        ),
        "default": (
            "layered cinematic atmospheric depth",
            "Subtle atmospheric perspective with gentle airborne haze and clean "
            "foreground, midground, and background depth separation.",
        ),
    },
    "anime_2d": {
        "winter": (
            "painterly winter mist depth",
            "Layered painterly winter mist and glowing snow particles creating deep "
            "multi-plane theatrical anime perspective.",
        ),
        "coastal": (
            "luminous seaside anime depth",
            "Luminous pastel sea mist, towering painted horizon clouds, and crisp "
            "multi-plane coastal depth.",
        ),
        "forest": (
            "painterly woodland depth",
            "Soft painterly forest haze and drifting glowing motes separating lush "
            "foreground foliage from distant painted canopies.",
        ),
        "night_neon": (
            "glowing anime night haze",
            "Soft luminous night mist and distant bokeh glow creating deep layered "
            "anime city perspective.",
        ),
        "storm": (
            "dramatic anime storm depth",
            "Sweeping painterly rain veils and towering storm clouds adding stark "
            "multi-plane depth.",
        ),
        "firelight": (
            "luminous ember haze depth",
            "Glowing painted smoke veils and rising spark trails carving dramatic "
            "atmospheric depth.",
        ),
        "golden_hour": (
            "warm painterly sunset depth",
            "Soft amber atmospheric glow and layered painted clouds extending deep "
            "toward the horizon.",
        ),
        "twilight": (
            "luminous twilight anime depth",
            "Soft violet-gold twilight haze and luminous mist layers enhancing "
            "painterly multi-plane depth.",
        ),
        "default": (
            "painterly anime atmospheric depth",
            "Luminous painterly atmospheric perspective with soft mist and rich "
            "multi-plane background separation.",
        ),
    },
    "cgi_3d": {
        "winter": (
            "volumetric winter fog depth",
            "Volumetric winter fog, floating ice crystals, and deep multi-plane "
            "atmospheric scatter across the scene.",
        ),
        "coastal": (
            "volumetric coastal haze depth",
            "Physically simulated coastal aerial perspective with sunlit mist and "
            "layered ocean-horizon depth.",
        ),
        "forest": (
            "volumetric forest haze depth",
            "Volumetric woodland fog and crisp sunbeams separating foreground trees "
            "from deep shadowed layers.",
        ),
        "night_neon": (
            "volumetric night fog depth",
            "Volumetric night haze dispersing practical light beams across deep "
            "layered foreground and background planes.",
        ),
        "storm": (
            "volumetric storm mist depth",
            "Dense volumetric storm mist and layered cloud banks intensifying spatial "
            "scale and aerial perspective.",
        ),
        "firelight": (
            "volumetric smoke depth",
            "Volumetric backlit smoke plumes and drifting ember particles building "
            "rich three-dimensional depth.",
        ),
        "golden_hour": (
            "volumetric golden haze depth",
            "Warm volumetric sunset haze catching sunbeams and separating distant "
            "silhouettes cleanly.",
        ),
        "twilight": (
            "volumetric twilight depth",
            "Soft volumetric twilight atmosphere with cool aerial perspective and "
            "deep layered depth cues.",
        ),
        "default": (
            "volumetric CGI atmospheric depth",
            "Subtle volumetric atmospheric haze and crisp multi-plane depth "
            "separation across foreground and horizon.",
        ),
    },
    "cartoon_stylized": {
        "winter": (
            "stylized winter depth layers",
            "Layered stylized winter mist and crisp color-shifted background planes "
            "giving clear playful depth.",
        ),
        "coastal": (
            "stylized coastal horizon depth",
            "Clean pastel sea-haze layers and bold simplified horizon silhouettes "
            "building sunny spatial depth.",
        ),
        "forest": (
            "stylized woodland depth planes",
            "Color-stepped stylized forest mist separating bold foreground trees "
            "from soft painted distant groves.",
        ),
        "night_neon": (
            "stylized night glow depth",
            "Soft glowing night-haze layers separating vibrant foreground silhouettes "
            "from simplified city horizons.",
        ),
        "storm": (
            "stylized storm atmosphere depth",
            "Layered graphic storm clouds and sweeping stylized mist bands creating "
            "dramatic spatial depth.",
        ),
        "firelight": (
            "stylized smoke & glow depth",
            "Bold warm glowing haze and simplified curling smoke planes adding rich "
            "visual depth.",
        ),
        "golden_hour": (
            "stylized golden-hour depth",
            "Warm color-shifted golden haze layering foreground shapes cleanly over "
            "soft distant backgrounds.",
        ),
        "twilight": (
            "stylized twilight depth layers",
            "Cohesive pastel twilight depth planes gently softening the distant "
            "horizon for clean foreground focus.",
        ),
        "default": (
            "stylized atmospheric depth",
            "Layered stylized atmospheric perspective with clean color-shifted "
            "background haze and crisp foreground separation.",
        ),
    },
}

_OPTICS_BY_STYLE: dict[VisualStyle, tuple[str, str]] = {
    "live_action_realism": (
        "35mm live-action optics & framing",
        "Photorealistic live-action 35mm cinema lens cinematography with natural "
        "optical depth of field, balanced widescreen composition, and authentic "
        "surface textures",
    ),
    "anime_2d": (
        "2D anime cel-shaded framing",
        "Theatrical 2D anime film cinematography with crisp hand-drawn cel-shaded "
        "linework, expressive painterly background art, and layered staging",
    ),
    "cgi_3d": (
        "3D CGI optics & shaders",
        "High-end 3D CGI feature cinematography with physically based shaders, "
        "finely sculpted surfaces, and natural virtual cinema lens depth of field",
    ),
    "cartoon_stylized": (
        "stylized cartoon framing",
        "Stylized animated cartoon feature art direction with bold clean shapes, "
        "expressive staging, and a cohesive curated color palette",
    ),
}


def _match_scene_key(text: str, matchers: tuple[_SceneMatcher, ...]) -> str:
    for matcher in matchers:
        if matcher.pattern.search(text) is not None:
            return matcher.key
    return "default"


def _resolve_camera_cue(camera_preset_id: str | None) -> tuple[str, str] | None:
    if camera_preset_id is None:
        return None
    normalized = camera_preset_id.strip().lower()
    if not normalized:
        return None
    known = _CAMERA_PRESET_CUES.get(normalized)
    if known is not None:
        return (f"camera: {normalized}", known[1])
    readable = re.sub(r"[^a-z0-9]+", " ", normalized).strip()
    if not readable:
        return None
    return (f"camera: {normalized}", f"controlled {readable} camera movement")


def _join_prompt_with_sentences(original: str, sentences: list[str]) -> str:
    if not sentences:
        return original
    suffix = " ".join(sentences)
    if original[-1] in ".!?":
        return f"{original} {suffix}"
    return f"{original}. {suffix}"


def polish_cinema_prompt(
    prompt: str,
    visual_style: VisualStyle = "live_action_realism",
    camera_preset_id: str | None = None,
    include_atmosphere: bool = True,
) -> PromptPolishResult:
    """Transform a plain user prompt into a structured, style-faithful cinema prompt."""
    if visual_style not in _VALID_VISUAL_STYLES:
        raise RequestValidationError(
            f"Unsupported visual_style '{visual_style}'.",
            diagnostic_detail=f"visual_style={visual_style!r}",
        )

    cleaned_prompt = _WHITESPACE_RE.sub(" ", prompt).strip()
    if not cleaned_prompt:
        raise RequestValidationError("Prompt must contain at least one non-whitespace character.")

    camera_cue = _resolve_camera_cue(camera_preset_id)
    negative_prompt = _NEGATIVE_PROMPTS_BY_STYLE[visual_style]
    added_cues: list[str] = []

    if visual_style == "custom_raw":
        clauses: list[str] = []
        if camera_cue is not None:
            added_cues.append(camera_cue[0])
            clauses.append(camera_cue[1])
        else:
            added_cues.append("structural framing")
            clauses.append("clear focal framing with steady composition")

        if _HAS_EXPLICIT_LIGHTING_RE.search(cleaned_prompt) is None:
            added_cues.append("coherent lighting")
            clauses.append("coherent directional lighting")

        added_cues.append("continuous motion")
        clauses.append("smooth continuous subject motion")

        if include_atmosphere:
            added_cues.append("spatial depth")
            clauses.append("clean foreground-to-background depth")

        structural_sentence = ", ".join(clauses)
        structural_sentence = structural_sentence[0].upper() + structural_sentence[1:] + "."
        polished_prompt = _join_prompt_with_sentences(cleaned_prompt, [structural_sentence])
        return PromptPolishResult(
            original_prompt=cleaned_prompt,
            polished_prompt=polished_prompt,
            suggested_negative_prompt=negative_prompt,
            visual_style=visual_style,
            added_cues=added_cues,
        )

    lighting_key = _match_scene_key(cleaned_prompt, _LIGHTING_MATCHERS)
    motion_key = _match_scene_key(cleaned_prompt, _MOTION_MATCHERS)
    atmosphere_key = lighting_key

    optics_label, optics_clause = _OPTICS_BY_STYLE[visual_style]
    added_cues.append(optics_label)
    if camera_cue is not None:
        added_cues.append(camera_cue[0])
        optics_sentence = f"{optics_clause}, guided by a {camera_cue[1]}."
    else:
        optics_sentence = f"{optics_clause}."

    lighting_map = _LIGHTING_BY_STYLE[visual_style]
    lighting_label, lighting_sentence = lighting_map.get(lighting_key, lighting_map["default"])
    added_cues.append(lighting_label)

    motion_map = _MOTION_BY_STYLE[visual_style]
    motion_label, motion_sentence = motion_map.get(motion_key, motion_map["default"])
    added_cues.append(motion_label)

    sentences: list[str] = [optics_sentence, lighting_sentence, motion_sentence]

    if include_atmosphere:
        atmosphere_map = _ATMOSPHERE_BY_STYLE[visual_style]
        atmo_label, atmo_sentence = atmosphere_map.get(atmosphere_key, atmosphere_map["default"])
        added_cues.append(atmo_label)
        sentences.append(atmo_sentence)

    polished_prompt = _join_prompt_with_sentences(cleaned_prompt, sentences)
    return PromptPolishResult(
        original_prompt=cleaned_prompt,
        polished_prompt=polished_prompt,
        suggested_negative_prompt=negative_prompt,
        visual_style=visual_style,
        added_cues=added_cues,
    )


__all__ = [
    "STARTER_TEMPLATES",
    "PromptPolishResult",
    "StarterTemplate",
    "polish_cinema_prompt",
]
