"""
Claude settings kept on the device: the API key, the on/off switch, and the
features Claude last recommended.

Stored as claude.json in the app's private storage (android.allow_backup is off,
so it is not copied into Android backups). The file is not encrypted. It holds
the key in plain text, like any app-private file, so the dialog tells the user
to use a key with a spend limit.
"""

import json
import os
import threading

from app.forecasting.feature_catalog import normalize_specs

FILENAME = "claude.json"


class ClaudeSettings:
    def __init__(self, folder):
        self._path = os.path.join(folder, FILENAME)
        self._lock = threading.Lock()
        self.api_key = ""
        self.enabled = False
        self.specs = []
        self._load()

    # -- state ---------------------------------------------------------------

    @property
    def has_key(self):
        return bool(self.api_key)

    def masked_key(self):
        key = self.api_key
        if not key:
            return ""
        return key[:7] + "..." + key[-4:] if len(key) > 14 else "saved"

    def active_specs(self):
        """Specs to train with: only when switched on, with a key, and with suggestions."""
        return list(self.specs) if (self.enabled and self.api_key and self.specs) else None

    # -- changes -------------------------------------------------------------

    def set_key(self, key):
        self.api_key = (key or "").strip()
        if not self.api_key:
            self.enabled = False
        self._save()

    def remove_key(self):
        self.api_key = ""
        self.enabled = False
        self._save()

    def set_enabled(self, enabled):
        self.enabled = bool(enabled) and bool(self.api_key)
        self._save()

    def set_specs(self, specs):
        self.specs = normalize_specs(specs)
        self._save()

    # -- file ----------------------------------------------------------------

    def _load(self):
        try:
            with open(self._path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            return                          # no file yet, or unreadable: start empty
        self.api_key = str(data.get("api_key") or "").strip()
        self.enabled = bool(data.get("enabled")) and bool(self.api_key)
        self.specs = normalize_specs(data.get("specs"))

    def _save(self):
        payload = {"api_key": self.api_key, "enabled": self.enabled, "specs": self.specs}
        with self._lock:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            tmp = self._path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self._path)
