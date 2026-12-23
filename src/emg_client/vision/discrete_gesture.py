"""Discrete gesture label catalog, trial planning with drag-reorder, and events.csv contract."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from emg_client.config.models import (
    ConfigValidationError,
    DiscreteCollectionConfig,
    GestureLabelItem,
)
from emg_client.vision.augmentation_hook import (
    DataAugmentationHook,
    apply_discrete_hook_if_enabled,
)

EVENT_CSV_COLUMNS: tuple[str, ...] = ("start", "end", "name", "kind")
EVENT_COLUMNS: tuple[str, ...] = EVENT_CSV_COLUMNS
DEFAULT_EVENT_KIND = "gesture"

VALID_TRIAL_STRATEGIES = {"sequential", "balanced_random"}
SUPPORTED_ASSET_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"}


class DiscreteDetectionStatus(StrEnum):
    """Detection outcome for a single discrete gesture trial action window (DEC-001 / DEC-028)."""

    DETECTED = "detected"
    TIMEOUT_NO_MOTION = "timeout_no_motion"
    TIMEOUT_TRUNCATED = "timeout_truncated"
    UNCERTAIN = "uncertain"
    ABORTED = "aborted"


def _csv_escape(value: str) -> str:
    if any(ch in value for ch in (",", '"', "\n", "\r")):
        return '"' + value.replace('"', '""') + '"'
    return value


class GestureLabelCatalog:
    """Mutable catalog for discrete gesture labels with CRUD and optional image/GIF binding."""

    def __init__(self, labels: Iterable[GestureLabelItem] | None = None) -> None:
        if labels is None:
            raw_list = DiscreteCollectionConfig().labels
        else:
            raw_list = [
                GestureLabelItem(
                    code=int(item.code),
                    name=str(item.name).strip(),
                    asset_path=item.asset_path,
                )
                for item in labels
            ]

        if not any(item.code == 0 for item in raw_list):
            raw_list.insert(0, GestureLabelItem(code=0, name="无", asset_path=None))

        seen_codes: set[int] = set()
        validated: list[GestureLabelItem] = []
        for item in raw_list:
            item.validate()
            if item.code in seen_codes:
                raise ConfigValidationError(f"Duplicate gesture label code={item.code}")
            if item.asset_path is not None:
                norm_asset = self.validate_asset_path(item.asset_path, verify_exists=False)
                item = GestureLabelItem(code=item.code, name=item.name, asset_path=norm_asset)
            seen_codes.add(item.code)
            validated.append(item)

        self._labels: list[GestureLabelItem] = validated

    @classmethod
    def from_config(cls, config: DiscreteCollectionConfig) -> GestureLabelCatalog:
        config.validate()
        return cls(config.labels)

    @staticmethod
    def validate_asset_path(
        asset_path: str | Path | None,
        *,
        verify_exists: bool = False,
    ) -> str | None:
        """Validate optional local image/GIF asset path (DEC-001)."""
        if asset_path is None:
            return None
        text = str(asset_path).strip()
        if not text:
            return None
        path_obj = Path(text)
        ext = path_obj.suffix.lower()
        if ext not in SUPPORTED_ASSET_EXTENSIONS:
            raise ConfigValidationError(
                f"Unsupported gesture asset extension {ext!r} for {text!r}; "
                f"expected one of {sorted(SUPPORTED_ASSET_EXTENSIONS)}"
            )
        if verify_exists and not path_obj.is_file():
            raise ConfigValidationError(f"Gesture asset file does not exist: {text!r}")
        return str(path_obj)

    def list_labels(self, *, include_idle: bool = True) -> list[GestureLabelItem]:
        """Return gesture labels in catalog order."""
        if include_idle:
            return [
                GestureLabelItem(code=item.code, name=item.name, asset_path=item.asset_path)
                for item in self._labels
            ]
        return self.active_labels()

    def active_labels(self) -> list[GestureLabelItem]:
        """Return non-idle (code != 0) gesture labels eligible for trial generation."""
        return [
            GestureLabelItem(code=item.code, name=item.name, asset_path=item.asset_path)
            for item in self._labels
            if item.code != 0
        ]

    def get_label(self, code: int) -> GestureLabelItem | None:
        for item in self._labels:
            if item.code == code:
                return GestureLabelItem(code=item.code, name=item.name, asset_path=item.asset_path)
        return None

    def find_by_name(self, name: str) -> GestureLabelItem | None:
        target = name.strip()
        for item in self._labels:
            if item.name == target:
                return GestureLabelItem(code=item.code, name=item.name, asset_path=item.asset_path)
        return None

    def add_label(
        self,
        name: str,
        *,
        code: int | None = None,
        asset_path: str | Path | None = None,
        verify_asset_exists: bool = False,
    ) -> GestureLabelItem:
        """Add a new gesture label to the catalog."""
        clean_name = name.strip()
        if not clean_name:
            raise ConfigValidationError("Gesture label name must not be empty")

        if code is None:
            assigned_code = max((item.code for item in self._labels), default=0) + 1
        else:
            assigned_code = int(code)

        if assigned_code <= 0:
            raise ConfigValidationError(
                f"Custom gesture label code must be >= 1, got {assigned_code}"
            )
        if any(item.code == assigned_code for item in self._labels):
            raise ConfigValidationError(f"Gesture label code={assigned_code} already exists")

        norm_asset = self.validate_asset_path(asset_path, verify_exists=verify_asset_exists)
        new_item = GestureLabelItem(code=assigned_code, name=clean_name, asset_path=norm_asset)
        new_item.validate()
        self._labels.append(new_item)
        return GestureLabelItem(
            code=new_item.code,
            name=new_item.name,
            asset_path=new_item.asset_path,
        )

    def update_label(
        self,
        code: int,
        *,
        name: str | None = None,
        asset_path: str | Path | None = None,
        clear_asset: bool = False,
        verify_asset_exists: bool = False,
    ) -> GestureLabelItem:
        """Update an existing gesture label's name and/or bound asset path."""
        for idx, item in enumerate(self._labels):
            if item.code == code:
                new_name = item.name if name is None else name.strip()
                if not new_name:
                    raise ConfigValidationError("Gesture label name must not be empty")
                if clear_asset:
                    new_asset: str | None = None
                elif asset_path is not None:
                    new_asset = self.validate_asset_path(
                        asset_path,
                        verify_exists=verify_asset_exists,
                    )
                else:
                    new_asset = item.asset_path

                updated = GestureLabelItem(code=code, name=new_name, asset_path=new_asset)
                updated.validate()
                self._labels[idx] = updated
                return GestureLabelItem(
                    code=updated.code,
                    name=updated.name,
                    asset_path=updated.asset_path,
                )
        raise KeyError(f"Gesture label code={code} not found")

    def bind_asset(
        self,
        code: int,
        asset_path: str | Path | None,
        *,
        verify_exists: bool = True,
    ) -> GestureLabelItem:
        """Bind or clear an optional local image/GIF asset for a gesture label."""
        if asset_path is None or not str(asset_path).strip():
            return self.update_label(code, clear_asset=True)
        return self.update_label(
            code,
            asset_path=asset_path,
            verify_asset_exists=verify_exists,
        )

    def remove_label(self, code: int) -> GestureLabelItem:
        """Remove a non-idle gesture label by code."""
        if code == 0:
            raise ConfigValidationError("Cannot remove idle placeholder gesture code=0")
        for idx, item in enumerate(self._labels):
            if item.code == code:
                return self._labels.pop(idx)
        raise KeyError(f"Gesture label code={code} not found")

    def to_config_labels(self) -> list[GestureLabelItem]:
        return self.list_labels(include_idle=True)

    def apply_to_config(self, config: DiscreteCollectionConfig) -> DiscreteCollectionConfig:
        config.labels = self.to_config_labels()
        config.validate()
        return config


@dataclass(slots=True)
class DiscreteTrialItem:
    """Single scheduled trial item in a discrete collection session."""

    trial_no: int
    gesture_code: int
    gesture_name: str
    asset_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DiscreteTrialPlan:
    """Ordered trial sequence for a discrete session with sequential/random generation & swap."""

    def __init__(
        self,
        items: Iterable[DiscreteTrialItem],
        *,
        strategy: str = "balanced_random",
        max_actions_per_session: int = 20,
    ) -> None:
        if strategy not in VALID_TRIAL_STRATEGIES:
            raise ConfigValidationError(
                f"Invalid trial strategy={strategy!r}; expected one of {VALID_TRIAL_STRATEGIES}"
            )
        if type(max_actions_per_session) is not int or max_actions_per_session < 1:
            raise ConfigValidationError(
                f"max_actions_per_session must be a positive integer, got {max_actions_per_session}"
            )

        raw_items = [
            DiscreteTrialItem(
                trial_no=idx + 1,
                gesture_code=int(item.gesture_code),
                gesture_name=str(item.gesture_name).strip(),
                asset_path=item.asset_path,
            )
            for idx, item in enumerate(items)
        ]
        if not raw_items:
            raise ConfigValidationError("DiscreteTrialPlan must contain at least 1 trial")
        if len(raw_items) > max_actions_per_session:
            raise ConfigValidationError(
                f"DiscreteTrialPlan length {len(raw_items)} exceeds "
                f"max_actions_per_session={max_actions_per_session} (CTX-008)"
            )
        for item in raw_items:
            if item.gesture_code == 0:
                raise ConfigValidationError(
                    "DiscreteTrialPlan cannot schedule idle placeholder code=0 as an active trial"
                )
            if not item.gesture_name:
                raise ConfigValidationError("DiscreteTrialItem.gesture_name must not be empty")

        self._items: list[DiscreteTrialItem] = raw_items
        self._strategy = strategy
        self._max_actions_per_session = max_actions_per_session

    @classmethod
    def generate(
        cls,
        source: GestureLabelCatalog | DiscreteCollectionConfig | Iterable[GestureLabelItem],
        *,
        num_trials: int = 20,
        strategy: str = "balanced_random",
        seed: int | None = None,
        max_actions_per_session: int | None = None,
    ) -> DiscreteTrialPlan:
        """Generate a trial sequence using 'sequential' or 'balanced_random' strategy."""
        if isinstance(source, GestureLabelCatalog):
            catalog = source
            max_actions = 20 if max_actions_per_session is None else int(max_actions_per_session)
        elif isinstance(source, DiscreteCollectionConfig):
            source.validate()
            catalog = GestureLabelCatalog.from_config(source)
            max_actions = (
                source.max_actions_per_session
                if max_actions_per_session is None
                else int(max_actions_per_session)
            )
        else:
            catalog = GestureLabelCatalog(source)
            max_actions = 20 if max_actions_per_session is None else int(max_actions_per_session)

        if strategy not in VALID_TRIAL_STRATEGIES:
            raise ConfigValidationError(
                f"Invalid trial strategy={strategy!r}; expected one of {VALID_TRIAL_STRATEGIES}"
            )
        if not (1 <= num_trials <= max_actions):
            raise ConfigValidationError(
                f"num_trials must be between 1 and {max_actions} (CTX-008), got {num_trials}"
            )

        active = catalog.active_labels()
        if not active:
            raise ConfigValidationError(
                "Cannot generate DiscreteTrialPlan: no active gesture labels (code != 0)"
            )

        pool: list[GestureLabelItem] = []
        if strategy == "sequential":
            for idx in range(num_trials):
                pool.append(active[idx % len(active)])
        else:
            base_count = num_trials // len(active)
            remainder = num_trials % len(active)
            for idx, gesture in enumerate(active):
                count = base_count + (1 if idx < remainder else 0)
                pool.extend(gesture for _ in range(count))
            rng = random.Random(seed)
            rng.shuffle(pool)

        items = [
            DiscreteTrialItem(
                trial_no=idx + 1,
                gesture_code=label.code,
                gesture_name=label.name,
                asset_path=label.asset_path,
            )
            for idx, label in enumerate(pool[:num_trials])
        ]
        return cls(
            items,
            strategy=strategy,
            max_actions_per_session=max_actions,
        )

    @property
    def strategy(self) -> str:
        return self._strategy

    @property
    def max_actions_per_session(self) -> int:
        return self._max_actions_per_session

    @property
    def items(self) -> list[DiscreteTrialItem]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> DiscreteTrialItem:
        return self._items[index]

    def __iter__(self):
        return iter(self._items)

    def _renumber(self) -> None:
        for idx, item in enumerate(self._items):
            item.trial_no = idx + 1

    def swap_items(self, idx_a: int, idx_b: int) -> list[DiscreteTrialItem]:
        """Swap two trial positions (0-based) and synchronize 1-based trial_no numbering."""
        n = len(self._items)
        if not (0 <= idx_a < n) or not (0 <= idx_b < n):
            raise IndexError(f"swap_items indices ({idx_a}, {idx_b}) out of range for length {n}")
        if idx_a != idx_b:
            self._items[idx_a], self._items[idx_b] = self._items[idx_b], self._items[idx_a]
            self._renumber()
        return list(self._items)

    def move_item(self, from_idx: int, to_idx: int) -> list[DiscreteTrialItem]:
        """Drag-move a trial from from_idx to to_idx (0-based) and renumber trial_no."""
        n = len(self._items)
        if not (0 <= from_idx < n) or not (0 <= to_idx < n):
            raise IndexError(
                f"move_item indices ({from_idx} -> {to_idx}) out of range for length {n}"
            )
        if from_idx != to_idx:
            moved = self._items.pop(from_idx)
            self._items.insert(to_idx, moved)
            self._renumber()
        return list(self._items)

    def to_list(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self._items]


@dataclass(slots=True)
class DiscreteGestureEvent:
    """Single discrete gesture event aligned to EMG time axis and exportable to events.csv."""

    start: float
    end: float
    name: str
    kind: str = DEFAULT_EVENT_KIND
    trial_no: int = 1
    gesture_code: int = 1
    onset_host_mono_ns: int | None = None
    offset_host_mono_ns: int | None = None
    window_start_host_mono_ns: int = 0
    window_end_host_mono_ns: int = 0
    detection_status: str = DiscreteDetectionStatus.DETECTED.value
    peak_velocity_m_s: float = 0.0
    sub_mode: str = "fast_transition"
    asset_path: str | None = None
    augmented: bool = False
    motion_diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.detection_status, DiscreteDetectionStatus):
            self.detection_status = self.detection_status.value
        valid_statuses = {s.value for s in DiscreteDetectionStatus}
        if self.detection_status not in valid_statuses:
            raise ValueError(
                f"Invalid detection_status={self.detection_status!r}; "
                f"expected one of {sorted(valid_statuses)}"
            )

    @property
    def is_detected(self) -> bool:
        return self.detection_status == DiscreteDetectionStatus.DETECTED.value

    @property
    def is_complete_detected(self) -> bool:
        """True iff status is 'detected' with finite end > start (DEC-028 / P0-3)."""
        return (
            self.detection_status == DiscreteDetectionStatus.DETECTED.value
            and math.isfinite(self.start)
            and math.isfinite(self.end)
            and self.end > self.start
        )

    @property
    def has_motion_interval(self) -> bool:
        return self.detection_status in {
            DiscreteDetectionStatus.DETECTED.value,
            DiscreteDetectionStatus.TIMEOUT_TRUNCATED.value,
        }

    def should_write_csv_row(self, *, include_no_motion: bool = False) -> bool:
        """Return True iff this trial belongs in primary training events.csv (DEC-028 / P0-3).

        Only complete 'detected' trials with finite `end > start` enter events.csv.
        `timeout_truncated`, `uncertain`, `timeout_no_motion`, and `aborted` are strictly
        kept in `events_timing.csv` and excluded from `events.csv`.
        """
        if not (math.isfinite(self.start) and math.isfinite(self.end) and self.end > self.start):
            return False
        if include_no_motion:
            return True
        return self.detection_status == DiscreteDetectionStatus.DETECTED.value

    def to_csv_row(self) -> str:
        """Format 4-column events.csv row ('start,end,name,kind') matching BundleWriter.kt:526."""
        return (
            f"{float(self.start):.6f},"
            f"{float(self.end):.6f},"
            f"{_csv_escape(self.name)},"
            f"{_csv_escape(self.kind)}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DiscreteGestureEvent:
        return cls(
            start=float(raw["start"]),
            end=float(raw["end"]),
            name=str(raw["name"]),
            kind=str(raw.get("kind", DEFAULT_EVENT_KIND)),
            trial_no=int(raw.get("trial_no", 1)),
            gesture_code=int(raw.get("gesture_code", 1)),
            onset_host_mono_ns=(
                int(raw["onset_host_mono_ns"])
                if raw.get("onset_host_mono_ns") is not None
                else None
            ),
            offset_host_mono_ns=(
                int(raw["offset_host_mono_ns"])
                if raw.get("offset_host_mono_ns") is not None
                else None
            ),
            window_start_host_mono_ns=int(raw.get("window_start_host_mono_ns", 0)),
            window_end_host_mono_ns=int(raw.get("window_end_host_mono_ns", 0)),
            detection_status=str(
                raw.get("detection_status", DiscreteDetectionStatus.DETECTED.value)
            ),
            peak_velocity_m_s=float(raw.get("peak_velocity_m_s", 0.0)),
            sub_mode=str(raw.get("sub_mode", "fast_transition")),
            asset_path=(
                str(raw["asset_path"]) if raw.get("asset_path") is not None else None
            ),
            augmented=bool(raw.get("augmented", False)),
            motion_diagnostics=dict(raw.get("motion_diagnostics", {})),
        )


def apply_discrete_event_hook(
    event: DiscreteGestureEvent,
    hook: DataAugmentationHook | None,
) -> DiscreteGestureEvent:
    """Zero-overhead wrapper to pass a DiscreteGestureEvent through DataAugmentationHook."""
    if hook is None or not hook.is_enabled():
        return event
    raw_in = event.to_dict()
    raw_out = apply_discrete_hook_if_enabled(raw_in, hook)
    if raw_out is raw_in:
        return event
    if "augmented" not in raw_out:
        raw_out = dict(raw_out)
        raw_out["augmented"] = True
    return DiscreteGestureEvent.from_dict(raw_out)


__all__ = [
    "DEFAULT_EVENT_KIND",
    "DiscreteDetectionStatus",
    "DiscreteGestureEvent",
    "DiscreteTrialItem",
    "DiscreteTrialPlan",
    "EVENT_COLUMNS",
    "EVENT_CSV_COLUMNS",
    "GestureLabelCatalog",
    "SUPPORTED_ASSET_EXTENSIONS",
    "VALID_TRIAL_STRATEGIES",
    "apply_discrete_event_hook",
]
