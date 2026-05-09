"""
Conversation Memory — stores and retrieves conversation history per session.
Enables context-aware follow-up questions.
"""
import time
import logging
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# In-memory session store
_sessions: dict[str, "ConversationMemory"] = {}

# Auto-cleanup: sessions older than this are purged
SESSION_TTL_SECONDS = 3600  # 1 hour


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""
    role: str          # "user" or "assistant"
    content: str       # The message content
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)  # confidence, route, etc.


@dataclass
class ConversationMemory:
    """Stores conversation history for a session."""
    session_id: str
    turns: list[ConversationTurn] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    def add_user_message(self, content: str):
        self.turns.append(ConversationTurn(role="user", content=content))
        self.last_accessed = time.time()

    def add_assistant_message(self, content: str, metadata: dict | None = None):
        self.turns.append(ConversationTurn(
            role="assistant",
            content=content,
            metadata=metadata or {},
        ))
        self.last_accessed = time.time()

    def get_history_text(self, max_turns: int = 6) -> str:
        """Get recent conversation history as formatted text."""
        recent = self.turns[-max_turns * 2:] if len(self.turns) > max_turns * 2 else self.turns
        if not recent:
            return ""

        lines = []
        for turn in recent:
            prefix = "User" if turn.role == "user" else "Assistant"
            # Truncate long messages
            content = turn.content[:500] + "..." if len(turn.content) > 500 else turn.content
            lines.append(f"{prefix}: {content}")

        return "\n".join(lines)

    def get_last_user_query(self) -> str | None:
        """Get the most recent user message."""
        for turn in reversed(self.turns):
            if turn.role == "user":
                return turn.content
        return None

    def get_context_summary(self) -> str:
        """Get a brief summary of conversation context for the LLM."""
        if not self.turns:
            return ""

        return (
            f"[Conversation context: {len(self.turns)} previous messages. "
            f"Last topic: '{self.get_last_user_query()[:100]}...']"
        )


def get_or_create_session(session_id: str) -> ConversationMemory:
    """Get an existing session or create a new one."""
    _cleanup_old_sessions()

    if session_id not in _sessions:
        logger.info(f"Creating new session: {session_id}")
        _sessions[session_id] = ConversationMemory(session_id=session_id)
    else:
        _sessions[session_id].last_accessed = time.time()

    return _sessions[session_id]


def get_session(session_id: str) -> ConversationMemory | None:
    """Get an existing session, or None if it doesn't exist."""
    return _sessions.get(session_id)


def delete_session(session_id: str) -> bool:
    """Delete a session. Returns True if it existed."""
    if session_id in _sessions:
        del _sessions[session_id]
        return True
    return False


def list_sessions() -> list[dict]:
    """List all active sessions."""
    return [
        {
            "session_id": sid,
            "turns": len(mem.turns),
            "created_at": mem.created_at,
            "last_accessed": mem.last_accessed,
        }
        for sid, mem in _sessions.items()
    ]


def _cleanup_old_sessions():
    """Remove sessions that haven't been accessed recently."""
    now = time.time()
    expired = [
        sid for sid, mem in _sessions.items()
        if now - mem.last_accessed > SESSION_TTL_SECONDS
    ]
    for sid in expired:
        logger.info(f"Cleaning up expired session: {sid}")
        del _sessions[sid]
