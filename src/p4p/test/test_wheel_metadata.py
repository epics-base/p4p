"""Regression tests for wheel dependency metadata consistency (see issue #235)."""

import re
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BUILD_YML = _REPO_ROOT / '.github' / 'workflows' / 'build.yml'


def _section_text(text, section_header):
    match = re.search(
        r'^\s{2}' + re.escape(section_header) + r':.*?(?=^\s{2}\w|\Z)',
        text,
        re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise AssertionError('section %r not found in %s' % (section_header, _BUILD_YML))
    return match.group(0)


def _matrix_numpy_pin(section, *, row_split, row_predicate):
    prefix, delimiter = row_split
    parts = re.split(delimiter, prefix + section)
    for block in parts:
        if not row_predicate(block):
            continue
        pin_match = re.search(r'^\s+numpy:\s*(\S+)', block, re.MULTILINE)
        if pin_match is None:
            raise AssertionError('no numpy pin in matching matrix row in %s' % _BUILD_YML)
        return pin_match.group(1)
    raise AssertionError('no matching matrix row in %s' % _BUILD_YML)


class TestCp39WheelNumpyMetadata(unittest.TestCase):
    """Linux cp39 wheels must be built against NumPy 2 like macOS cp39."""

    @classmethod
    def setUpClass(cls):
        text = _BUILD_YML.read_text(encoding='utf-8')
        cls._manylinux = _section_text(text, 'manylinux')
        cls._native = _section_text(text, 'native')

    def test_manylinux_cp39_numpy_pin_matches_macos(self):
        linux_pin = _matrix_numpy_pin(
            self._manylinux,
            row_split=('\n        - ml:', r'\n        - ml:'),
            row_predicate=lambda block: 'cp39-cp39' in block and 'manylinux2014' in block,
        )
        macos_pin = _matrix_numpy_pin(
            self._native,
            row_split=('\n          - os:', r'\n          - os:'),
            row_predicate=lambda block: (
                'macos-latest' in block
                and re.search(r'^\s+py:\s+"3\.9"\s*$', block, re.MULTILINE) is not None
            ),
        )
        self.assertEqual(
            linux_pin,
            macos_pin,
            'manylinux cp39 and macOS 3.9 must use the same NumPy build pin so '
            'wheel Requires-Dist agrees across platforms',
        )

    def test_manylinux_cp39_build_uses_numpy2(self):
        """Building with NumPy 1.x emits numpy<2 in metadata; cp39 must use NumPy 2."""
        linux_pin = _matrix_numpy_pin(
            self._manylinux,
            row_split=('\n        - ml:', r'\n        - ml:'),
            row_predicate=lambda block: 'cp39-cp39' in block and 'manylinux2014' in block,
        )
        self.assertRegex(linux_pin, r'^numpy==2\.', linux_pin)


if __name__ == '__main__':
    unittest.main()