"""Runtime settings, loaded from environment variables or a local `.env` file."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MissingSettingError(RuntimeError):
    """A setting needed for the current operation is not configured."""


class Settings(BaseSettings):
    # utf-8-sig tolerates the BOM that Windows Notepad writes.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8-sig", extra="ignore"
    )

    sec_contact_email: str | None = None
    anthropic_api_key: SecretStr | None = None
    data_dir: Path = Path("data")

    @cached_property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def require_sec_contact_email(self) -> str:
        """Return the SEC contact email, or fail with a clear message.

        Checked lazily (at the first network call, not at import) so offline
        code paths and tests never need it.
        """
        if not self.sec_contact_email:
            raise MissingSettingError(
                "SEC_CONTACT_EMAIL is not set. SEC fair-access rules require a contact "
                "email in the User-Agent. Add it to .env (see .env.example)."
            )
        return self.sec_contact_email
