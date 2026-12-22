"""Is a trained model fast enough on this PC, and does it stay fast enough?

Two measurements, both one image at a time and with the images already in memory, as a camera
delivers them:

* **back to back** - the next image starts as soon as the previous one is judged.  Gives the time
  per image and an estimate of the highest rate that can be kept.
* **at the target rate** - images arrive on a fixed clock, like a triggered camera, for the chosen
  time.  An image is *in time* when it is judged before the next one arrives, *late* when it is
  not, and *skipped* when newer images arrived before it could even be started (a camera
  buffer holding only the newest image).

This module holds the clock and the arithmetic only.  It knows nothing about models, so every rule
can be tested with an artificial clock.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
import json
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

from app.core.inference_timing import timing_percentiles

SPEED_TEST_VERSION = 1
RESULT_FOLDER = "benchmarks"
RESULT_PATTERN = "speed_test_*.json"

MINIMUM_FPS, MAXIMUM_FPS = 0.1, 500.0
DEFAULT_TARGET_FPS = 10.0
# Test lengths offered on the page: seconds.  A short test answers the question; a long one also
# shows what heat and other programs do.
TEST_LENGTHS = (30, 120, 600)
DEFAULT_TEST_LENGTH = 30

WARMUP_IMAGES = 10
BACK_TO_BACK_SECONDS = 5.0
BACK_TO_BACK_MINIMUM_IMAGES = 20
# Part of the time between two images that must stay free before a rate is called steady.
RESERVE = 0.20

VERDICT_STABLE = "stable"  # every image in time, with reserve
VERDICT_TIGHT = "tight"  # every image in time, but almost no reserve
VERDICT_UNSTABLE = "unstable"  # a few images were late or skipped
VERDICT_TOO_SLOW = "too_slow"  # the model cannot keep the rate at all
# Up to this share of missed images the rate itself is possible and something disturbed it.
OCCASIONAL_MISS_SHARE = 0.05

# time.sleep() can overshoot by a fraction of a millisecond, so the last part is waited actively.
_ACTIVE_WAIT_SECONDS = 0.002


class SpeedTestCancelled(RuntimeError):
    """Raised between two images when the caller asked to stop."""


@dataclass(frozen=True, slots=True)
class SpeedTestRequest:
    """What the operator chose."""

    target_fps: float = DEFAULT_TARGET_FPS
    duration_seconds: float = DEFAULT_TEST_LENGTH

    def __post_init__(self) -> None:
        if not isfinite(self.target_fps) or not MINIMUM_FPS <= self.target_fps <= MAXIMUM_FPS:
            raise ValueError(f"The target must be between {MINIMUM_FPS:g} and {MAXIMUM_FPS:g} FPS.")
        if not isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("The test length must be positive.")

    @property
    def period_ms(self) -> float:
        """Time between two images."""
        return 1000.0 / self.target_fps

    @property
    def image_count(self) -> int:
        """How many images arrive during the test."""
        return max(int(round(self.target_fps * self.duration_seconds)), 1)


@dataclass(frozen=True, slots=True)
class PacedImage:
    """One image of the test at the target rate; times are seconds since the test started."""

    arrival: float
    started: float | None = None
    finished: float | None = None

    @property
    def skipped(self) -> bool:
        return self.finished is None

    @property
    def compute_ms(self) -> float | None:
        """Time the model worked on the image."""
        return None if self.finished is None or self.started is None else (self.finished - self.started) * 1000

    @property
    def response_ms(self) -> float | None:
        """Time from the arrival of the image to its decision, waiting included."""
        return None if self.finished is None else (self.finished - self.arrival) * 1000


def measure_back_to_back(
    judge: Callable[[int], object],
    *,
    seconds: float = BACK_TO_BACK_SECONDS,
    minimum_images: int = BACK_TO_BACK_MINIMUM_IMAGES,
    clock: Callable[[], float] = perf_counter,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[float], None] = lambda _fraction: None,
) -> list[float]:
    """Judge images without a pause and return the time each one took, in milliseconds."""
    times: list[float] = []
    started = clock()
    while True:
        elapsed = clock() - started
        if elapsed >= seconds and len(times) >= minimum_images:
            return times
        if cancelled():
            raise SpeedTestCancelled("Speed test stopped.")
        before = clock()
        judge(len(times))
        times.append((clock() - before) * 1000)
        progress(min(elapsed / seconds, len(times) / minimum_images, 1.0))


def measure_at_target_rate(
    judge: Callable[[int], object],
    request: SpeedTestRequest,
    *,
    clock: Callable[[], float] = perf_counter,
    wait: Callable[[float], None] = sleep,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int, int], None] = lambda _arrived, _total: None,
) -> list[PacedImage]:
    """Let images arrive on a fixed clock and judge each one as soon as possible.

    When several images arrived while the model was busy, only the newest is judged and the others
    are recorded as skipped.  The test therefore always takes the chosen time, even for a model
    that is far too slow.
    """
    period = 1.0 / request.target_fps
    total = request.image_count
    images: list[PacedImage] = []
    start = clock()
    index = 0
    while index < total:
        if cancelled():
            raise SpeedTestCancelled("Speed test stopped.")
        progress(index, total)
        arrival = index * period
        now = clock() - start
        if now < arrival:
            remaining = arrival - now
            if remaining > _ACTIVE_WAIT_SECONDS:
                wait(remaining - _ACTIVE_WAIT_SECONDS)
            while clock() - start < arrival:
                pass
            now = clock() - start
        newest = min(int(floor(now / period + 1e-9)), total - 1)
        for passed in range(index, newest):
            images.append(PacedImage(arrival=passed * period))
        index = max(newest, index)
        begun = clock() - start
        judge(index)
        images.append(PacedImage(arrival=index * period, started=begun, finished=clock() - start))
        index += 1
    progress(total, total)
    return images


@dataclass(frozen=True, slots=True)
class SpeedTestResult:
    """The answer, with everything needed to show it again later."""

    target_fps: float
    duration_seconds: float
    verdict: str
    image_count: int
    in_time: int
    late: int
    skipped: int
    typical_ms: float
    slowest_ms: float
    steady_fps: float
    fastest_fps: float
    # (arrival in seconds, time the model worked on it, time from arrival to decision), in order of
    # arrival; the two times are milliseconds, or None for a skipped image.
    images: tuple[tuple[float, float | None, float | None], ...] = ()
    at_target: dict[str, float] = field(default_factory=dict)
    back_to_back: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def period_ms(self) -> float:
        return 1000.0 / self.target_fps

    @property
    def missed(self) -> int:
        return self.late + self.skipped

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["images"] = [
            [round(arrival, 4), *(None if ms is None else round(ms, 3) for ms in times)] for arrival, *times in self.images
        ]
        return {
            "speed_test_version": SPEED_TEST_VERSION,
            "notice": (
                "Speed of the trained checkpoint on this PC with images already in memory. Camera, PLC and file "
                "saving are not included, and this is not a qualification of the production application."
            ),
            **payload,
        }

    @classmethod
    def from_dict(cls, payload: object) -> "SpeedTestResult":
        if not isinstance(payload, dict) or payload.get("speed_test_version") != SPEED_TEST_VERSION:
            raise ValueError("This is not a speed test result this version can read.")
        try:
            verdict = str(payload["verdict"])
            if verdict not in (VERDICT_STABLE, VERDICT_TIGHT, VERDICT_UNSTABLE, VERDICT_TOO_SLOW):
                raise ValueError("Unknown verdict.")
            result = cls(
                verdict=verdict,
                images=tuple(
                    (float(arrival), *(None if ms is None else float(ms) for ms in (compute, response)))
                    for arrival, compute, response in payload.get("images", ())
                ),
                at_target=dict(payload.get("at_target") or {}),
                back_to_back=dict(payload.get("back_to_back") or {}),
                details=dict(payload.get("details") or {}),
                **{name: int(payload[name]) for name in ("image_count", "in_time", "late", "skipped")},
                **{
                    name: float(payload[name])
                    for name in ("target_fps", "duration_seconds", "typical_ms", "slowest_ms", "steady_fps", "fastest_fps")
                },
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("The speed test result is incomplete.") from exc
        if result.target_fps <= 0 or result.image_count != result.in_time + result.missed:
            raise ValueError("The speed test result is inconsistent.")
        return result


def format_milliseconds(value: float) -> str:
    """Write a time with the digits that matter: 100, 33.3, 6.67."""
    text = f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def round_down_fps(fps: float) -> float:
    """Round a rate down to a number worth typing: whole from 10 up, one decimal below."""
    if fps >= 10:
        return float(floor(fps + 1e-9))
    return max(floor(fps * 10 + 1e-9) / 10, MINIMUM_FPS)


def assess(
    request: SpeedTestRequest,
    images: Sequence[PacedImage],
    back_to_back_ms: Sequence[float],
    details: dict[str, Any] | None = None,
) -> SpeedTestResult:
    """Turn the two measurements into the answer."""
    period = request.period_ms
    responses = [image.response_ms for image in images if image.response_ms is not None]
    computed = [image.compute_ms for image in images if image.compute_ms is not None]
    if not responses or not back_to_back_ms:
        raise ValueError("The speed test measured no image.")
    skipped = sum(image.skipped for image in images)
    late = sum(response > period for response in responses)
    missed = skipped + late
    at_target = timing_percentiles(computed)
    back_to_back = timing_percentiles(list(back_to_back_ms))
    # The same rule as the industrial benchmark: 95 of 100 images within 80 % of the time available.
    usable = 1000.0 * (1.0 - RESERVE)
    estimate = usable / back_to_back["p95_ms"]
    response_p95 = timing_percentiles(responses)["p95_ms"]
    if missed == 0 and response_p95 <= period * (1.0 - RESERVE):
        verdict = VERDICT_STABLE
        # Just shown to be steady, whatever the estimate from the other measurement says.
        steady = max(round_down_fps(estimate), request.target_fps)
    elif missed == 0:
        verdict = VERDICT_TIGHT
        steady = round_down_fps(min(estimate, usable / response_p95))
    else:
        verdict = VERDICT_UNSTABLE if missed <= max(OCCASIONAL_MISS_SHARE * len(images), 1) else VERDICT_TOO_SLOW
        # Never recommend a rate that was just shown not to hold.
        steady = round_down_fps(min(estimate, usable / at_target["p95_ms"], request.target_fps * (1.0 - RESERVE)))
    return SpeedTestResult(
        target_fps=request.target_fps,
        duration_seconds=request.duration_seconds,
        verdict=verdict,
        image_count=len(images),
        in_time=len(images) - missed,
        late=late,
        skipped=skipped,
        typical_ms=at_target["p50_ms"],
        slowest_ms=max(computed),
        steady_fps=steady,
        fastest_fps=1000.0 / back_to_back["p50_ms"],
        images=tuple((image.arrival, image.compute_ms, image.response_ms) for image in images),
        at_target=at_target,
        back_to_back=back_to_back,
        details=dict(details or {}),
    )


@dataclass(frozen=True, slots=True)
class TimeBar:
    """One bar of the graph: the slowest image of a short stretch of the test."""

    start: float
    end: float
    slowest_ms: float | None  # None: every image of the stretch was skipped
    missed: int
    count: int


def time_bars(result: SpeedTestResult, maximum_bars: int) -> list[TimeBar]:
    """Group the images into at most ``maximum_bars`` bars without ever hiding a late or skipped one."""
    images = result.images
    if not images or maximum_bars < 1:
        return []
    size = max(ceil(len(images) / maximum_bars), 1)
    period = 1.0 / result.target_fps
    bars = []
    for first in range(0, len(images), size):
        group = images[first : first + size]
        measured = [compute for _arrival, compute, _response in group if compute is not None]
        bars.append(
            TimeBar(
                start=group[0][0],
                end=group[-1][0] + period,
                slowest_ms=max(measured) if measured else None,
                missed=sum(response is None or response > result.period_ms for _arrival, _compute, response in group),
                count=len(group),
            )
        )
    return bars


def write_result(path: Path, result: SpeedTestResult) -> Path:
    """Write the result; an interrupted write never leaves a file that looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result.to_dict(), ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return path


def read_result(path: Path) -> SpeedTestResult:
    return SpeedTestResult.from_dict(json.loads(path.read_text(encoding="utf-8")))


def latest_result(run_directory: Path) -> SpeedTestResult | None:
    """Return the newest readable speed test of a run, or ``None``."""
    for path in sorted((run_directory / RESULT_FOLDER).glob(RESULT_PATTERN), reverse=True):
        try:
            return read_result(path)
        except (OSError, ValueError):
            continue
    return None
