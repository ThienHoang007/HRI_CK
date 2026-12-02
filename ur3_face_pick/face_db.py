"""
Persistent face database: names, job titles ("chức vụ") and SFace embeddings.

Only 128-d feature vectors are stored, never face images. Data lives in
<db_dir>/people.json and <db_dir>/embeddings.npz and can be deleted per person.
"""

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Cosine-similarity threshold recommended for SFace by OpenCV (same person if >= 0.363)
SFACE_COSINE_THRESHOLD = 0.363


@dataclass
class Person:
    person_id: str
    name: str
    role: str = ''        # role key from roles.yaml (boss, janitor, customer, other); '' = unknown
    title: str = ''       # spoken job title, e.g. "lao công"
    color: str = ''       # kept for databases from the favourite-colour version
    created: float = field(default_factory=time.time)
    last_seen: float = 0.0
    visits: int = 0


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceDatabase:

    def __init__(self, db_dir: str, threshold: float = SFACE_COSINE_THRESHOLD):
        self.db_dir = os.path.expanduser(db_dir)
        self.threshold = threshold
        self.people: Dict[str, Person] = {}
        self.embeddings: Dict[str, np.ndarray] = {}   # person_id -> (k, 128) normalized
        os.makedirs(self.db_dir, exist_ok=True)
        self.load()

    # ------------------------------------------------------------------ persistence
    @property
    def _json_path(self) -> str:
        return os.path.join(self.db_dir, 'people.json')

    @property
    def _npz_path(self) -> str:
        return os.path.join(self.db_dir, 'embeddings.npz')

    def load(self) -> None:
        self.people, self.embeddings = {}, {}
        if os.path.exists(self._json_path):
            known = set(Person.__dataclass_fields__)
            with open(self._json_path, 'r', encoding='utf-8') as f:
                for item in json.load(f):
                    p = Person(**{k: v for k, v in item.items() if k in known})
                    self.people[p.person_id] = p
        if os.path.exists(self._npz_path):
            data = np.load(self._npz_path)
            self.embeddings = {k: data[k] for k in data.files if k in self.people}

    def save(self) -> None:
        tmp = self._json_path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump([asdict(p) for p in self.people.values()], f, ensure_ascii=False, indent=2)
        os.replace(tmp, self._json_path)
        np.savez(self._npz_path, **self.embeddings)

    # ------------------------------------------------------------------ operations
    def add_person(self, name: str, role: str, title: str, embeddings: List[np.ndarray]) -> Person:
        if not embeddings:
            raise ValueError('At least one face embedding is required')
        person = Person(person_id=uuid.uuid4().hex[:8], name=name.strip(), role=role, title=title)
        self.people[person.person_id] = person
        self.embeddings[person.person_id] = np.stack([_normalize(e) for e in embeddings])
        self.save()
        return person

    def clear(self) -> None:
        """Forget everybody."""
        self.people, self.embeddings = {}, {}
        self.save()

    def delete_person(self, person_id: str) -> bool:
        if person_id not in self.people:
            return False
        del self.people[person_id]
        self.embeddings.pop(person_id, None)
        self.save()
        return True

    def set_role(self, person_id: str, role: str, title: str) -> None:
        self.people[person_id].role = role
        self.people[person_id].title = title
        self.save()

    def mark_seen(self, person_id: str) -> None:
        p = self.people[person_id]
        p.last_seen = time.time()
        p.visits += 1
        self.save()

    def match(self, embedding: np.ndarray) -> Tuple[Optional[Person], float]:
        """
        Best match among known people (max cosine over each person's stored embeddings).
        Returns (person, score) or (None, best_score) when below the threshold (stranger).
        """
        query = _normalize(embedding)
        best_id, best = None, -1.0
        for pid, embs in self.embeddings.items():
            score = float(np.max(embs @ query))
            if score > best:
                best_id, best = pid, score
        if best_id is not None and best >= self.threshold:
            return self.people[best_id], best
        return None, best
