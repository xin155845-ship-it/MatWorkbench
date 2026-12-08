"""Explicit UI identities and scoped drafts, independent of scientific records."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

if TYPE_CHECKING:
    from PySide6.QtCore import QSettings

_UNSET = object()


@dataclass
class WorkspaceContext:
    project_id: str | None = None
    editing_structure_id: str | None = None
    viewed_run_id: str | None = None
    page: str = "model"

    def snapshot(self) -> tuple[str | None, str | None, str | None, str]:
        """Capture immutable identity for a later asynchronous callback check."""
        return self.project_id, self.editing_structure_id, self.viewed_run_id, self.page

    def matches(self, project_id: str | None, editing_structure_id: str | None | object = _UNSET) -> bool:
        """Omitting structure checks project only; explicit None checks absence."""
        return self.project_id == project_id and (
            editing_structure_id is _UNSET or self.editing_structure_id == editing_structure_id)


class DraftStore:
    """JSON drafts under their own versioned QSettings namespace.

    Callers provide stable project/structure IDs. Missing IDs have an explicit
    namespace and never inherit another object's draft. This class intentionally
    neither reads nor migrates legacy structure_parameters or global drafts.
    """

    def __init__(self, settings: QSettings):
        self.settings = settings

    @staticmethod
    def _part(value: str | None) -> str:
        if value is None:
            return "none"
        if not isinstance(value, str) or not value:
            raise ValueError("草稿范围须使用非空的稳定标识")
        return "id-" + quote(value, safe="")

    def key(self, scope: str, project_id: str | None = None, structure_id: str | None = None) -> str:
        if not isinstance(scope, str) or not scope:
            raise ValueError("草稿类型不能为空")
        return (f"drafts/v1/{quote(scope, safe='')}/project/{self._part(project_id)}"
                f"/structure/{self._part(structure_id)}")

    def load(self, scope: str, project_id: str | None = None, structure_id: str | None = None,
             default: Any = None) -> Any:
        raw = self.settings.value(self.key(scope, project_id, structure_id))
        if raw is not None:
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict) and payload.get("schema_version") == 1 and "value" in payload:
                    return payload["value"]
            except (ValueError, TypeError):
                pass
        # Preserve unreadable/future data and prevent a caller mutating default.
        return deepcopy(default)

    def save(self, scope: str, value: Any, project_id: str | None = None, structure_id: str | None = None) -> None:
        key = self.key(scope, project_id, structure_id)
        encoded = json.dumps({"schema_version": 1, "value": value}, ensure_ascii=False, allow_nan=False)
        self.settings.setValue(key, encoded)

    def remove(self, scope: str, project_id: str | None = None, structure_id: str | None = None) -> None:
        self.settings.remove(self.key(scope, project_id, structure_id))
