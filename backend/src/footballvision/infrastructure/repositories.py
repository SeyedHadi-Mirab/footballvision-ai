from __future__ import annotations

from footballvision.matches.service import Match, MatchRepository


class InMemoryMatchRepository(MatchRepository):
    def __init__(self) -> None:
        self._matches: dict[str, Match] = {}

    def add(self, match: Match) -> Match:
        self._matches[match.id] = match
        return match

    def get(self, match_id: str) -> Match | None:
        return self._matches.get(match_id)

    def list(self) -> list[Match]:
        return sorted(self._matches.values(), key=lambda match: match.created_at, reverse=True)
