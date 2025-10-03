import pytest

from core.application.utils.split_user_full_name import split_user_full_name
from core.domain.exceptions import ImproperlyConfigured


@pytest.mark.unit
@pytest.mark.parametrize(
    "name, expected",
    [
        ("Ada Lovelace", ("Ada", "Lovelace")),
        ("Prince", ("Prince", "")),
        ("  Angela   Yu  ", ("Angela", "Yu")),
        ("John Ronald Reuel Tolkien", ("John Ronald Reuel", "Tolkien")),
    ],
)
def test_split_user_full_name(name, expected):
    assert split_user_full_name(name) == expected


@pytest.mark.unit
@pytest.mark.parametrize("bad", [None, "", "   "])
def test_split_user_full_name_raises(bad):
    with pytest.raises(ImproperlyConfigured):
        split_user_full_name(bad)
