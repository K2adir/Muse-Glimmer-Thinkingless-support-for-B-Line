"""Small Python repair tasks. Each tuple contains a prompt, grader and test count."""

REPAIRS = {
    "retry": (
        """Fix retry_delay in solution.py. Keep its signature and return integer seconds.
The first retry is attempt 0. Exponential backoff is 2 ** attempt seconds.
Retry-After sets a minimum delay only when the header is a string of ASCII
digits after stripping surrounding spaces and tabs. Ignore missing or malformed
headers, including dates. The cap is a hard maximum even for a valid header.
Assume attempts 0 through 30, nonnegative integer caps and headers of up to
80 characters or None. Do not sleep or make requests.

def retry_delay(attempt, retry_after=None, cap=60):
    delay = min(cap, 2 ** (attempt + 1))
    if retry_after:
        return int(retry_after)
    return delay
""",
        """import unittest
from solution import retry_delay


class Test(unittest.TestCase):
    def test_zero_based_backoff(self):
        self.assertEqual([retry_delay(i) for i in range(4)], [1, 2, 4, 8])

    def test_header_is_a_floor(self):
        self.assertEqual(retry_delay(3, '2'), 8)
        self.assertEqual(retry_delay(0, '0'), 1)

    def test_padded_header(self):
        result = retry_delay(1, '  009\\t')
        self.assertIs(type(result), int)
        self.assertEqual(result, 9)

    def test_bad_headers(self):
        for value in ('', ' ', '+99', '-7', '1.5', '12s', '9_0', '\\uff19', '99\\n',
                      'Wed, 21 Oct 2015 07:28:00 GMT'):
            self.assertEqual(retry_delay(2, value), 4, repr(value))

    def test_cap_applies_to_both(self):
        self.assertEqual(retry_delay(30), 60)
        self.assertEqual(retry_delay(0, '999', cap=7), 7)
        self.assertEqual(retry_delay(3, '99', cap=0), 0)
""",
        5,
    ),
    "ttl": (
        """Fix TTLCache in solution.py. Keep the public signatures.
Each instance stores string keys and arbitrary values, including None.
Use only the supplied nondecreasing integer time in seconds. A put replaces
the value and its expiration. An entry stored at t is live only while
now < t + ttl. A nonpositive integer ttl removes any existing value immediately.
A get returns the live value or default and never extends the lifetime.

class TTLCache:
    def __init__(self):
        self.data = {}

    def put(self, key, value, ttl, now):
        if ttl > 0:
            self.data.setdefault(key, (value, now + ttl))

    def get(self, key, now, default=None):
        if key in self.data:
            value, expiry = self.data[key]
            if now <= expiry:
                return value or default
        return default
""",
        """import unittest
from solution import TTLCache


class Test(unittest.TestCase):
    def test_expiry_boundary_and_no_refresh(self):
        c = TTLCache()
        c.put('a', 'hit', 5, 10)
        self.assertEqual(c.get('a', 14), 'hit')
        self.assertEqual(c.get('a', 15, 'miss'), 'miss')

    def test_overwrite_resets_deadline(self):
        c = TTLCache()
        c.put('a', 1, 2, 0)
        c.put('a', 2, 10, 1)
        self.assertEqual(c.get('a', 4), 2)
        c.put('a', 3, 1, 5)
        self.assertIsNone(c.get('a', 7))

    def test_nonpositive_put_invalidates(self):
        for ttl in (0, -3):
            c = TTLCache()
            c.put('a', 1, 10, 0)
            c.put('a', 2, ttl, 1)
            self.assertEqual(c.get('a', 1, 'miss'), 'miss')

    def test_falsy_values_are_hits(self):
        for value in (0, False, '', None):
            c = TTLCache()
            c.put('k', value, 2, 0)
            self.assertIs(c.get('k', 1, 'miss'), value)

    def test_independent_keys_and_instances(self):
        c = TTLCache()
        c.put('a', 1, 1, 0)
        c.put('b', 2, 5, 0)
        self.assertIsNone(TTLCache().get('b', 0))
        self.assertIsNone(c.get('a', 2))
        self.assertEqual(c.get('b', 2), 2)
""",
        5,
    ),
}
