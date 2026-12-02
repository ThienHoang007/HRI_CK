"""
Understanding short Vietnamese spoken answers (output of the speech recogniser).

- parse_yes_no("Có, mình muốn")          -> True
- parse_color("mình thích màu xanh lá")  -> "green"   ("xanh" alone -> AMBIGUOUS_BLUE_GREEN)
- parse_name("Tôi tên là Nguyễn Thiện")  -> "Nguyễn Thiện"
"""

import re
import unicodedata
from typing import Iterable, Optional

AMBIGUOUS_BLUE_GREEN = 'ambiguous'

# Phrases Whisper tends to hallucinate on silence/noise (YouTube-style endings)
HALLUCINATIONS = (
    'cảm ơn các bạn đã', 'cảm ơn các bạn đã theo dõi', 'hẹn gặp lại', 'đăng ký kênh',
    'subscribe', 'like và share', 'video này', 'ghiền mì gõ', 'xin chào và hẹn gặp lại',
)

YES_WORDS = ('có', 'ừ', 'ừm', 'vâng', 'đúng', 'đồng ý', 'ok', 'oke', 'okay', 'được', 'muốn', 'chắc chắn', 'yes', 'phải')
NO_WORDS = ('không', 'thôi', 'khỏi', 'chưa', 'đừng', 'no', 'sai')
FILLERS = ('dạ', 'à', 'ờ', 'ơ', 'thì', 'ạ', 'nhé', 'nha', 'ha', 'vậy')

COLOR_KEYWORDS = [   # checked in order: specific phrases before the bare "xanh"
    ('green', ('xanh lá', 'xanh lục', 'lá cây', 'màu lá', 'green')),
    ('blue', ('xanh dương', 'xanh da trời', 'xanh biển', 'xanh nước biển', 'xanh lam', 'màu lam', 'blue')),
    ('red', ('đỏ', 'red')),
    ('yellow', ('vàng', 'yellow')),
]

NAME_PREFIXES = (
    'tên của tôi là', 'tên của mình là', 'tên của em là', 'tên của anh là', 'tên của chị là',
    'tôi tên là', 'mình tên là', 'em tên là', 'anh tên là', 'chị tên là', 'tớ tên là', 'con tên là',
    'tên tôi là', 'tên mình là', 'tên em là', 'tên anh là', 'tên chị là', 'tên tớ là',
    'tôi là', 'mình là', 'em là', 'anh là', 'chị là', 'tớ là', 'tên là', 'tôi tên', 'mình tên', 'là',
)
NAME_SUFFIXES = ('ạ', 'nhé', 'nha', 'đó', 'đấy', 'ấy')


def normalize(text: str) -> str:
    """Lower-case, NFC, strip punctuation and extra spaces."""
    text = unicodedata.normalize('NFC', text or '').lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def is_hallucination(text: str) -> bool:
    t = normalize(text)
    return not t or any(h in t for h in HALLUCINATIONS)


def _has_word(text: str, phrase: str) -> bool:
    return re.search(rf'(^|\s){re.escape(phrase)}(\s|$)', text) is not None


def parse_yes_no(text: str) -> Optional[bool]:
    """True for yes, False for no, None if unclear."""
    words = [w for w in normalize(text).split() if w not in FILLERS]
    if not words:
        return None
    t = ' '.join(words)
    # The first meaningful word decides short answers ("có", "không muốn", "có chứ")
    for phrase in sorted(YES_WORDS + NO_WORDS, key=len, reverse=True):
        if t == phrase or t.startswith(phrase + ' '):
            return phrase in YES_WORDS
    has_no = any(_has_word(t, w) for w in NO_WORDS)
    has_yes = any(_has_word(t, w) for w in YES_WORDS)
    if has_no and not has_yes:
        return False
    if has_yes and not has_no:
        return True
    return None


def parse_color(text: str, allowed: Iterable[str] = ('red', 'green', 'blue', 'yellow')) -> Optional[str]:
    """Colour key, AMBIGUOUS_BLUE_GREEN for a bare "xanh", or None."""
    t = normalize(text)
    allowed = set(allowed)
    for color, keys in COLOR_KEYWORDS:
        if color in allowed and any(_has_word(t, k) for k in keys):
            return color
    if _has_word(t, 'xanh') and ({'blue', 'green'} & allowed):
        return AMBIGUOUS_BLUE_GREEN
    return None


def parse_name(text: str, max_words: int = 4) -> Optional[str]:
    """Extract a person name from an answer such as "Dạ, em tên là Lan ạ"."""
    t = normalize(text)
    words = [w for w in t.split() if w not in ('dạ', 'à', 'ờ', 'xin', 'chào', 'chào bạn', 'vâng')]
    t = ' '.join(words)
    for prefix in sorted(NAME_PREFIXES, key=len, reverse=True):
        idx = t.find(prefix + ' ')
        if idx != -1:
            t = t[idx + len(prefix) + 1:]
            break
    words = t.split()
    while words and words[-1] in NAME_SUFFIXES:
        words.pop()
    if not words or len(words) > max_words or any(w.isdigit() for w in words):
        return None
    return ' '.join(w.capitalize() for w in words)
