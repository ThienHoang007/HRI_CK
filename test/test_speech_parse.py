"""Unit tests for understanding spoken Vietnamese answers."""

import pytest

from ur3_face_pick.speech_parse import (
    AMBIGUOUS_BLUE_GREEN, is_hallucination, parse_color, parse_name, parse_yes_no,
)


@pytest.mark.parametrize('text, expected', [
    ('Có', True), ('có.', True), ('Dạ có ạ', True), ('Có, mình muốn', True), ('Vâng', True),
    ('Ừ', True), ('Đồng ý', True), ('OK', True), ('Được chứ', True), ('Muốn', True), ('Đúng rồi', True),
    ('Không', False), ('Không muốn', False), ('Dạ không ạ', False), ('Thôi', False),
    ('Không phải', False), ('Chưa cần', False), ('Sai rồi', False),
    ('', None), ('Hôm nay trời đẹp', None),
])
def test_yes_no(text, expected):
    assert parse_yes_no(text) is expected


@pytest.mark.parametrize('text, expected', [
    ('Đỏ', 'red'), ('Mình thích màu đỏ', 'red'), ('màu vàng', 'yellow'),
    ('Xanh lá cây', 'green'), ('xanh lục', 'green'), ('Xanh dương', 'blue'),
    ('xanh da trời', 'blue'), ('Xanh nước biển nhé', 'blue'),
    ('Xanh', AMBIGUOUS_BLUE_GREEN), ('màu tím', None), ('', None),
])
def test_color(text, expected):
    assert parse_color(text) == expected


def test_color_respects_allowed_set():
    assert parse_color('màu vàng', allowed=['red', 'blue']) is None
    assert parse_color('xanh', allowed=['blue']) == AMBIGUOUS_BLUE_GREEN


@pytest.mark.parametrize('text, expected', [
    ('Thiện', 'Thiện'), ('Tôi tên là Thiện', 'Thiện'), ('Dạ, em tên là Lan ạ', 'Lan'),
    ('Tên tôi là Nguyễn Văn An', 'Nguyễn Văn An'), ('Mình là Hoa nhé', 'Hoa'),
    ('Tên của tôi là Minh.', 'Minh'), ('', None),
    ('Tôi tên là một hai ba bốn năm sáu', None),
])
def test_name(text, expected):
    assert parse_name(text) == expected


def test_hallucination_filter():
    assert is_hallucination('Cảm ơn các bạn đã theo dõi video này')
    assert is_hallucination('   ')
    assert not is_hallucination('Có')
