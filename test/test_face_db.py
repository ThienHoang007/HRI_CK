"""Unit tests for the face database (matching, stranger rejection, persistence, deletion)."""

import json

import numpy as np

from ur3_face_pick.face_db import FaceDatabase

rng = np.random.default_rng(0)


def noisy(v, scale=0.05):
    return v + scale * rng.standard_normal(v.shape)


def test_enrol_match_and_reject_stranger(tmp_path):
    db = FaceDatabase(str(tmp_path))
    thien, son, stranger = (rng.standard_normal(128) for _ in range(3))
    a = db.add_person('Thiện', 'boss', 'sếp', [noisy(thien) for _ in range(5)])
    b = db.add_person('Sơn', 'janitor', 'lao công', [noisy(son) for _ in range(5)])

    p, score = db.match(noisy(thien))
    assert p.person_id == a.person_id and p.role == 'boss' and score > 0.9
    p, _ = db.match(noisy(son))
    assert p.person_id == b.person_id and p.title == 'lao công'
    p, score = db.match(stranger)
    assert p is None and score < db.threshold


def test_persistence_and_unicode_names(tmp_path):
    face = rng.standard_normal(128)
    FaceDatabase(str(tmp_path)).add_person('Nguyễn Văn Ánh', 'customer', 'khách hàng', [face])
    p, _ = FaceDatabase(str(tmp_path)).match(noisy(face))
    assert p.name == 'Nguyễn Văn Ánh' and p.role == 'customer'


def test_old_colour_database_still_loads(tmp_path):
    face = rng.standard_normal(128)
    db = FaceDatabase(str(tmp_path))
    pid = db.add_person('thien', '', '', [face]).person_id
    # Rewrite the JSON as the previous version stored it (colour, no role)
    path = tmp_path / 'people.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    for item in data:
        item.pop('role'), item.pop('title')
        item['color'] = 'blue'
    path.write_text(json.dumps(data), encoding='utf-8')
    p = FaceDatabase(str(tmp_path)).people[pid]
    assert p.role == '' and p.color == 'blue'


def test_delete_and_set_role(tmp_path):
    db = FaceDatabase(str(tmp_path))
    face = rng.standard_normal(128)
    p = db.add_person('A', '', '', [face])
    db.set_role(p.person_id, 'janitor', 'lao công')
    assert FaceDatabase(str(tmp_path)).people[p.person_id].role == 'janitor'
    assert db.delete_person(p.person_id)
    assert FaceDatabase(str(tmp_path)).match(face)[0] is None


def test_clear_forgets_everybody(tmp_path):
    db = FaceDatabase(str(tmp_path))
    face = rng.standard_normal(128)
    db.add_person('A', 'boss', 'sếp', [face])
    db.clear()
    assert FaceDatabase(str(tmp_path)).people == {}
    assert db.match(face)[0] is None
