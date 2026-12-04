"""
Claude settings kept on the device: the API key, the on/off switch, and for each ticker
the features Claude chose last time and the day it chose them.

Stored as claude.json in the app's private storage (android.allow_backup is off,
so it is not copied into Android backups). The file is not encrypted. It holds
the key in plain text, like any app-private file, so the dialog tells the user
to use a key with a spend limit.
"""

import datetime
import json
import os
import threading

from app import config
from app.forecasting.feature_catalog import normalize_specs

FILENAME = "claude.json"


class ClaudeSettings:
    def __init__(self, folder):
        self._path = os.path.join(folder, FILENAME)
        self._lock = threading.Lock()
        self.api_key = ""
        self.enabled = False
        self.coins = {}                     # symbol -> {"specs": [...], "searched": "YYYY-MM-DD"}
        self._load()

    # -- state ---------------------------------------------------------------

    @property
    def has_key(self):
        return bool(self.api_key)

    @property
    def active(self):
        """Claude takes part in training: switched on and a key is saved."""
        return self.enabled and self.has_key

    def masked_key(self):
        key = self.api_key
        if not key:
            return ""
        return key[:7] + "..." + key[-4:] if len(key) > 14 else "saved"

    def specs_for(self, symbol):
        """The features Claude chose for this ticker last time (an empty list if none)."""
        return list(self.coins.get(symbol, {}).get("specs", []))

    def needs_search(self, symbol, today=None):
        """True when Claude has never searched this ticker, or did it too long ago."""
        searched = self.coins.get(symbol, {}).get("searched")
        if not searched:
            return True
        today = today or datetime.date.today()
        try:
            age = (today - datetime.date.fromisoformat(searched)).days
        except ValueError:
            return True
        return age >= config.CLAUDE_RESEARCH_DAYS or age < 0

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

    def save_search(self, symbol, specs, today=None):
        """Remember what Claude chose for a ticker, and that the search ran today."""
        day = (today or datetime.date.today()).isoformat()
        self.coins[symbol] = {"specs": normalize_specs(specs), "searched": day}
        self._save()

    def forget_features(self):
        """Drop every saved choice, so Claude is asked again on the next refresh."""
        self.coins = {}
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
        coins = data.get("coins")
        if isinstance(coins, dict):
            for symbol, entry in coins.items():
                if isinstance(entry, dict):
                    self.coins[str(symbol)] = {
                        "specs": normalize_specs(entry.get("specs")),
                        "searched": str(entry.get("searched") or ""),
                    }

    def _save(self):
        payload = {"api_key": self.api_key, "enabled": self.enabled, "coins": self.coins}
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
