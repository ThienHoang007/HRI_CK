"""Unit tests for job-title parsing and role behaviour."""

import os

import pytest

from ur3_face_pick.roles import OTHER, RoleBook, clean_role_text

CFG = os.path.join(os.path.dirname(__file__), '..', 'config', 'roles.yaml')


@pytest.fixture(scope='module')
def book():
    return RoleBook.load(CFG)


@pytest.mark.parametrize('text, key', [
    ('Sếp', 'boss'), ('Tôi là sếp', 'boss'), ('xếp', 'boss'), ('Chức vụ của tôi là giám đốc', 'boss'),
    ('Lao công', 'janitor'), ('Mình là lao công ạ', 'janitor'), ('Tôi làm vệ sinh', 'janitor'),
    ('Nhân viên vệ sinh', 'janitor'), ('Khách hàng', 'customer'), ('Tôi là khách', 'customer'),
])
def test_known_roles(book, text, key):
    assert book.parse(text)[0] == key


def test_other_and_empty(book):
    assert book.parse('Tôi là kỹ sư phần mềm') == (OTHER, 'kỹ sư phần mềm')
    assert book.parse('') == (None, None)


def test_behaviour(book):
    assert book.greet('boss', 'sếp', 'Thiện') == 'Chào sếp Thiện.'
    assert book.task('boss') == 'wave'
    assert book.greet('janitor', 'lao công', 'Sơn') == 'Tôi sẽ lấy dụng cụ vệ sinh cho bạn.'
    assert book.task('janitor') == 'pick:red'
    assert book.give('janitor', 'lao công', 'Sơn') == 'Dụng cụ vệ sinh của bạn đây.'
    assert book.greet('customer', 'khách hàng', 'Lan') == 'Tôi sẽ lấy sản phẩm cho bạn.'
    assert book.task('customer') == 'pick:blue'
    assert book.give('customer', 'khách hàng', 'Lan') == 'Sản phẩm mà bạn đã đặt đây.'
    assert book.done('janitor', 'lao công', 'Sơn') == ''
    assert book.task(OTHER) == ''
    assert book.greet(OTHER, 'kỹ sư', 'An') == 'Chào An.'


def test_clean_role_text():
    assert clean_role_text('Dạ, em làm kế toán ạ') == 'kế toán'
    assert clean_role_text('') is None
