"""Official Google Gen AI SDK client with secure secret resolution and error handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.utils.config import DEFAULT_GEMINI_MODEL, get_gemini_api_key


@dataclass
class GeminiResponse:
    """Normalized response from Gemini API."""

    ok: bool
    text: str
    model: str
    error: Optional[str] = None


class GeminiClient:
    """Thin, safe wrapper around the official ``google-genai`` SDK."""

    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        api_key: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or DEFAULT_GEMINI_MODEL
        self._explicit_api_key = api_key

    def is_configured(self) -> bool:
        return bool(self._explicit_api_key or get_gemini_api_key())

    def generate(
        self,
        prompt: str,
        system_instruction: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
        response_mime_type: Optional[str] = None,
    ) -> GeminiResponse:
        """Call Gemini safely without ever logging or exposing API credentials."""
        api_key = self._explicit_api_key or get_gemini_api_key()
        if not api_key:
            return GeminiResponse(
                ok=False,
                text="",
                model=self.model_name,
                error=(
                    "Gemini API key is missing. Configure `GEMINI_API_KEY` in "
                    "`%USERPROFILE%\\.streamlit\\secrets.toml` or Streamlit Cloud Secrets."
                ),
            )

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_mime_type=response_mime_type,
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            raw_text = getattr(response, "text", None) or ""
            if not raw_text.strip():
                return GeminiResponse(
                    ok=False,
                    text="",
                    model=self.model_name,
                    error="Gemini returned an empty response.",
                )
            return GeminiResponse(ok=True, text=raw_text.strip(), model=self.model_name)
        except Exception as exc:
            msg = str(exc)
            # Redact anything resembling an API key just in case
            if api_key and api_key in msg:
                msg = msg.replace(api_key, "[REDACTED]")
            lower = msg.lower()
            if "429" in lower or "quota" in lower or "resource_exhausted" in lower:
                friendly = "Gemini API rate limit or quota exceeded. Please wait briefly and try again."
            elif "401" in lower or "403" in lower or "api key" in lower or "permission" in lower:
                friendly = "Gemini API authentication failed. Verify your GEMINI_API_KEY in Streamlit secrets."
            elif "timeout" in lower or "connection" in lower or "network" in lower:
                friendly = "Network error while contacting Gemini API. Check connectivity and retry."
            else:
                friendly = f"Gemini API request failed ({type(exc).__name__}): {msg[:220]}"
            return GeminiResponse(ok=False, text="", model=self.model_name, error=friendly)
