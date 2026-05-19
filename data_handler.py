"""
data_handler.py
---------------
Handles secure storage and management of candidate session data.

GDPR / Data Privacy compliance:
  - PII (email, phone) is encrypted at rest using Fernet symmetric encryption
  - Encryption key is sourced from DATA_ENCRYPTION_KEY env var (auto-generated if absent)
  - Session files are named by UUID — never by candidate name
  - All data is stored locally in a `sessions/` directory
  - No data is transmitted to any external service beyond the LLM API call
  - Data retention: 90 days per GDPR Article 5(1)(e)
"""

import json
import uuid
import re
import os
import hashlib
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# Fernet encryption — lazy import so missing dep gives a clear error
# ---------------------------------------------------------------------------

def _get_fernet():
    """Return an initialised Fernet instance, creating a key if necessary."""
    try:
        from cryptography.fernet import Fernet  # type: ignore
    except ImportError:
        raise ImportError(
            "The 'cryptography' package is required for PII encryption. "
            "Install it with: pip install cryptography"
        )

    key = os.getenv("DATA_ENCRYPTION_KEY")
    if not key:
        # Auto-generate and persist to .env the first time
        key = Fernet.generate_key().decode()
        _write_key_to_env(key)
    return Fernet(key.encode())


def _write_key_to_env(key: str):
    """Append DATA_ENCRYPTION_KEY to .env if it does not already exist there."""
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    try:
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                contents = f.read()
            if "DATA_ENCRYPTION_KEY" not in contents:
                with open(env_path, "a", encoding="utf-8") as f:
                    f.write(f"\nDATA_ENCRYPTION_KEY={key}\n")
        else:
            with open(env_path, "w", encoding="utf-8") as f:
                f.write(f"DATA_ENCRYPTION_KEY={key}\n")
        # Reload so the same process can use it
        os.environ["DATA_ENCRYPTION_KEY"] = key
    except OSError:
        # Non-fatal: key already in memory from os.environ assignment
        pass


# ---------------------------------------------------------------------------
# PII Encryption helpers
# ---------------------------------------------------------------------------

def encrypt_pii(value: Optional[str]) -> str:
    """
    Encrypt a PII string using Fernet symmetric encryption.
    Returns the encrypted token as a UTF-8 string prefixed with 'ENC::'.
    Returns an empty string if value is None/empty.
    """
    if not value:
        return ""
    fernet = _get_fernet()
    token = fernet.encrypt(value.encode("utf-8")).decode("utf-8")
    return f"ENC::{token}"


def decrypt_pii(token: Optional[str]) -> str:
    """
    Decrypt a Fernet-encrypted PII token.
    Returns the original string, or the token as-is if not encrypted.
    """
    if not token:
        return ""
    if not token.startswith("ENC::"):
        return token  # Already plaintext (legacy session)
    raw = token[5:]  # type: ignore[index]  # Strip 'ENC::' prefix
    fernet = _get_fernet()
    try:
        return fernet.decrypt(raw.encode("utf-8")).decode("utf-8")
    except Exception:
        return "[decryption error]"


# ---------------------------------------------------------------------------
# CandidateSession — Dataclass holding all candidate fields
# ---------------------------------------------------------------------------

@dataclass
class CandidateSession:
    """Holds all information collected during a candidate screening session."""

    # Session metadata
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed: bool = False

    # GDPR consent
    data_consent_obtained: bool = False
    consent_timestamp: Optional[str] = None

    # Candidate personal information
    full_name: Optional[str] = None
    email: Optional[str] = None       # Stored as ENC:: token on disk
    phone: Optional[str] = None       # Stored as ENC:: token on disk
    years_of_experience: Optional[str] = None
    desired_position: Optional[str] = None
    current_location: Optional[str] = None
    tech_stack: Optional[str] = None

    # Parsed tech stack (structured, from TECH_STACK_PARSE_PROMPT)
    parsed_tech_stack: dict = field(default_factory=dict)

    # Interview tracking
    technical_questions: list = field(default_factory=list)
    candidate_answers: list = field(default_factory=list)
    conversation_turns: int = 0

    def record_consent(self):
        """Mark that the candidate has provided GDPR consent."""
        self.data_consent_obtained = True
        self.consent_timestamp = datetime.now(timezone.utc).isoformat()

    def is_info_complete(self) -> bool:
        """Check if all required personal information fields have been collected."""
        return all([
            self.full_name,
            self.email,
            self.phone,
            self.years_of_experience,
            self.desired_position,
            self.current_location,
            self.tech_stack,
        ])

    def get_summary_dict(self) -> dict:
        """Return a human-readable summary of collected info (with PII masked)."""
        return {
            "name": self.full_name or "Not provided",
            "email": anonymize_email(decrypt_pii(self.email)) if self.email else "Not provided",
            "phone": anonymize_phone(decrypt_pii(self.phone)) if self.phone else "Not provided",
            "experience": self.years_of_experience or "Not provided",
            "desired_position": self.desired_position or "Not provided",
            "location": self.current_location or "Not provided",
            "tech_stack": self.tech_stack or "Not provided",
        }

    def get_filled_fields(self) -> list:
        """Return list of field names that have been filled."""
        fields_map = {
            "full_name": self.full_name,
            "email": self.email,
            "phone": self.phone,
            "years_of_experience": self.years_of_experience,
            "desired_position": self.desired_position,
            "current_location": self.current_location,
            "tech_stack": self.tech_stack,
        }
        return [k for k, v in fields_map.items() if v is not None]

    def get_progress_percentage(self) -> int:
        """Return info collection progress as a percentage (0-100)."""
        total_fields = 7
        filled = len(self.get_filled_fields())
        return int((filled / total_fields) * 100)

    def to_display_dict(self) -> dict:
        """
        Return a display-friendly dict for the UI sidebar.
        Email and phone are shown anonymized (never raw).
        """
        raw_email = decrypt_pii(self.email) if self.email else None
        raw_phone = decrypt_pii(self.phone) if self.phone else None
        return {
            "Full Name": self.full_name,
            "Email": anonymize_email(raw_email) if raw_email else None,
            "Phone": anonymize_phone(raw_phone) if raw_phone else None,
            "Experience": self.years_of_experience,
            "Desired Position": self.desired_position,
            "Location": self.current_location,
            "Tech Stack": self.tech_stack,
        }

    def get_tech_stack_tags(self) -> list:
        """Return a flat list of all technologies from the parsed tech stack dict."""
        tags = []
        for techs in self.parsed_tech_stack.values():
            if isinstance(techs, list):
                tags.extend(techs)
        # Fall back to a simple comma-split of raw tech_stack if parsing hasn't run yet
        if not tags and self.tech_stack:
            tags = [t.strip() for t in str(self.tech_stack).split(",") if t.strip()]
        return tags


# ---------------------------------------------------------------------------
# PII Anonymization helpers (for display / logging)
# ---------------------------------------------------------------------------

def anonymize_email(email: Optional[str]) -> str:
    """
    Mask email for safe display.
    Example: john.doe@example.com → jo**@e***.com
    """
    if not email or "@" not in email:
        return "***@***.***"
    local, domain = str(email).split("@", 1)
    masked_local = str(local)[0:2] + "**" if len(local) > 2 else "**"  # type: ignore[index]
    domain_parts = domain.split(".")
    masked_domain = str(domain_parts[0])[0] + "***" if domain_parts[0] else "***"
    tld = domain_parts[-1] if len(domain_parts) > 1 else "***"
    return f"{masked_local}@{masked_domain}.{tld}"


def anonymize_phone(phone: Optional[str]) -> str:
    """
    Mask phone number for safe display.
    Example: +91 9876543210 → ***-***-3210
    """
    if not phone:
        return "****"
    digits = re.sub(r"\D", "", phone)
    if len(digits) >= 4:
        return "***-***-" + str(digits)[-4:]  # type: ignore[index]
    return "****"


def hash_session_id(session_id: str) -> str:
    """Create a short hash of the session ID for display purposes."""
    return str(hashlib.sha256(session_id.encode()).hexdigest())[0:8].upper()  # type: ignore[index]


# ---------------------------------------------------------------------------
# Session persistence
# ---------------------------------------------------------------------------

SESSIONS_DIR = os.path.join(os.path.dirname(__file__), "sessions")


def ensure_sessions_dir():
    """Create the sessions directory if it doesn't exist."""
    os.makedirs(SESSIONS_DIR, exist_ok=True)


def save_session(session: CandidateSession) -> str:
    """
    Save candidate session data to a local JSON file.
    PII fields (email, phone) are encrypted before writing.
    File is named by UUID — never by candidate name (GDPR compliance).
    Returns the path of the saved file.
    """
    ensure_sessions_dir()

    data = asdict(session)  # type: ignore

    # Encrypt PII fields before writing to disk
    # Only encrypt if not already encrypted (idempotent)
    for pii_field in ("email", "phone"):
        val = data.get(pii_field)
        if val and not str(val).startswith("ENC::"):
            data[pii_field] = encrypt_pii(val)

    data["saved_at"] = datetime.now(timezone.utc).isoformat()
    data["data_retention_notice"] = (
        "Candidate data stored per TalentScout Data Privacy Policy. "
        "Data will be retained for 90 days from collection date per GDPR Article 5(1)(e). "
        "PII fields are encrypted at rest using Fernet symmetric encryption."
    )

    filename = f"session_{session.session_id}.json"
    filepath = os.path.join(SESSIONS_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return filepath


def load_session(session_id: str) -> Optional[CandidateSession]:
    """
    Load a previously saved session by session ID.
    Decrypts PII fields transparently.
    Returns None if not found.
    """
    filepath = os.path.join(SESSIONS_DIR, f"session_{session_id}.json")
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Remove metadata keys not in dataclass
    for key in ["saved_at", "data_retention_notice"]:
        data.pop(key, None)

    # Decrypt PII fields before populating the dataclass
    session = CandidateSession(**data)  # type: ignore
    # Keep encrypted values in the session object; decrypt lazily via decrypt_pii()
    return session


def list_sessions() -> list:
    """Return a list of all saved session IDs."""
    ensure_sessions_dir()
    files = os.listdir(SESSIONS_DIR)
    return [f.replace("session_", "").replace(".json", "") for f in files if f.endswith(".json")]


def purge_expired_sessions(retention_days: int = 90) -> int:
    """
    Delete session files older than `retention_days`.
    Returns the count of deleted files.
    """
    ensure_sessions_dir()
    now = datetime.now(timezone.utc)
    deleted: int = 0
    for fname in os.listdir(SESSIONS_DIR):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(SESSIONS_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            created_str = data.get("created_at", "")
            if created_str:
                created = datetime.fromisoformat(created_str)
                age_days = (now - created).days
                if age_days > retention_days:
                    os.remove(fpath)
                    deleted = deleted + 1  # type: ignore[operator]
        except Exception:
            pass  # Skip malformed files
    return deleted
