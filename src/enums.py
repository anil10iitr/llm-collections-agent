"""Shared enums for collections agent modules."""

from enum import Enum


class ConversationStrategy(str, Enum):
    COOPERATIVE = "cooperative"
    FIRM = "firm"
    ESCALATION = "escalation"
