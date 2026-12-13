"""Opt-in Miles integration. Importing this package does not import or modify Miles."""

from __future__ import annotations

from .patch import patch_miles

__all__ = ["patch_miles"]
