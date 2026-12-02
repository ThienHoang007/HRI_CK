"""
Job titles ("chức vụ") and what the robot does for each one (config/roles.yaml).

    book = RoleBook.load(path)
    key, title = book.parse("Tôi là lao công")      # -> ('janitor', 'lao công')
    book.greet(key, title, 'Sơn')                     # -> 'Chào Sơn! Mình lấy dụng cụ vệ sinh ...'
    book.task(key)                                    # -> 'pick:red'
"""

from typing import Dict, Optional, Tuple

import yaml

from ur3_face_pick.speech_parse import normalize

OTHER = 'other'

ROLE_PREFIXES = (
    'chức vụ của tôi là', 'chức vụ của mình là', 'chức vụ của em là', 'chức vụ tôi là',
    'chức vụ là', 'tôi đang làm', 'mình đang làm', 'em đang làm', 'tôi làm', 'mình làm', 'em làm',
    'tôi là', 'mình là', 'em là', 'tớ là', 'là', 'làm',
)
ROLE_SUFFIXES = ('ạ', 'nhé', 'nha', 'đó', 'đấy', 'ở đây', 'của công ty', 'công ty')


def clean_role_text(text: str, max_words: int = 5) -> Optional[str]:
    """Strip "tôi là ..." style prefixes and polite suffixes from a spoken job title."""
    t = ' '.join(w for w in normalize(text).split() if w not in ('dạ', 'à', 'ờ', 'vâng'))
    for prefix in sorted(ROLE_PREFIXES, key=len, reverse=True):
        if t.startswith(prefix + ' '):
            t = t[len(prefix) + 1:]
            break
    changed = True
    while changed:
        changed = False
        for suffix in ROLE_SUFFIXES:
            if t.endswith(' ' + suffix):
                t = t[:-len(suffix) - 1]
                changed = True
    words = t.split()
    if not words or len(words) > max_words:
        return None
    return ' '.join(words)


class RoleBook:

    def __init__(self, cfg: dict):
        self.roles: Dict[str, dict] = cfg.get('roles', {})
        self.default: dict = cfg.get('default', {})
        # (keyword, role key) sorted longest first so "nhân viên vệ sinh" beats "vệ sinh"
        self._keywords = sorted(
            ((normalize(k), key) for key, r in self.roles.items() for k in r.get('keywords', [])),
            key=lambda kv: len(kv[0]), reverse=True)

    @staticmethod
    def load(path: str) -> 'RoleBook':
        with open(path, 'r', encoding='utf-8') as f:
            return RoleBook(yaml.safe_load(f))

    def parse(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """(role key, title) from a spoken answer; key OTHER for an unlisted title, (None, None) if empty."""
        t = normalize(text)
        for keyword, key in self._keywords:
            if f' {keyword} ' in f' {t} ':
                return key, self.roles[key].get('title', keyword)
        title = clean_role_text(text)
        return (OTHER, title) if title else (None, None)

    def keywords(self):
        """All job-title keywords (for a speech-recognition grammar)."""
        return [k for k, _ in self._keywords]

    def _entry(self, key: str) -> dict:
        return self.roles.get(key, self.default)

    def _fmt(self, key: str, field: str, title: str, name: str) -> str:
        template = self._entry(key).get(field, '') or ''
        return template.format(name=name, title=title).strip()

    def greet(self, key: str, title: str, name: str) -> str:
        return self._fmt(key, 'greet', title, name) or f'Chào {name}!'

    def give(self, key: str, title: str, name: str) -> str:
        return self._fmt(key, 'give', title, name)

    def done(self, key: str, title: str, name: str) -> str:
        return self._fmt(key, 'done', title, name)

    def task(self, key: str) -> str:
        return (self._entry(key).get('task', '') or '').strip()
