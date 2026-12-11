"""Small coding tasks for the local agent testbed.

Each task: a spec, a function name, a reference implementation, visible test inputs (shown to the
agent and run as its "test tool") and hidden test inputs (ground truth, never shown). Expected
values come from the reference, so tests cannot be wrong. Specs carry edge cases on purpose, so
a small model fails some tasks and retries, which is where failure loops come from.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Task:
    name: str
    category: str
    spec: str
    signature: str
    ref: Callable
    visible: list[tuple]
    hidden: list[tuple]

    def cases(self, which: str) -> list[tuple[tuple, Any]]:
        ins = self.visible if which == "visible" else self.hidden
        return [(a, self.ref(*a)) for a in ins]


def _roman(n):
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def _rle(s):
    out, i = "", 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out += f"{j - i}{s[i]}"
        i = j
    return out


def _balanced(s):
    st, pairs = [], {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c in "([{":
            st.append(c)
        elif c in pairs:
            if not st or st.pop() != pairs[c]:
                return False
    return not st


def _merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _snake(s):
    out = ""
    for i, c in enumerate(s):
        if c.isupper():
            if i and (not s[i - 1].isupper() or (i + 1 < len(s) and s[i + 1].islower())):
                out += "_"
            out += c.lower()
        else:
            out += c
    return out


def _version_cmp(a, b):
    x = [int(p) for p in a.split(".")]
    y = [int(p) for p in b.split(".")]
    n = max(len(x), len(y))
    x += [0] * (n - len(x))
    y += [0] * (n - len(y))
    return (x > y) - (x < y)


def _duration(s):
    import re
    tot = 0
    for num, unit in re.findall(r"(\d+)([hms])", s):
        tot += int(num) * {"h": 3600, "m": 60, "s": 1}[unit]
    return tot


def _add_minutes(t, m):
    h, mm = map(int, t.split(":"))
    x = (h * 60 + mm + m) % 1440
    return f"{x // 60:02d}:{x % 60:02d}"


def _luhn(s):
    d = [int(c) for c in s if c.isdigit()]
    if len(d) < 2 or any(not (c.isdigit() or c == " ") for c in s):
        return False
    tot = 0
    for i, v in enumerate(reversed(d)):
        if i % 2:
            v *= 2
            if v > 9:
                v -= 9
        tot += v
    return tot % 10 == 0


def _isbn10(s):
    s = s.replace("-", "")
    if len(s) != 10 or not s[:9].isdigit() or not (s[9].isdigit() or s[9] == "X"):
        return False
    tot = sum((10 - i) * int(c) for i, c in enumerate(s[:9])) + (10 if s[9] == "X" else int(s[9]))
    return tot % 11 == 0


def _spiral(m):
    out = []
    m = [row[:] for row in m]
    while m:
        out += m.pop(0)
        if m and m[0]:
            for row in m:
                out.append(row.pop())
        if m:
            out += m.pop()[::-1]
        if m and m[0]:
            for row in m[::-1]:
                out.append(row.pop(0))
        m = [r for r in m if r]
    return out


def _islands(g):
    g = [list(r) for r in g]
    h, w, n = len(g), len(g[0]) if g else 0, 0
    for i in range(h):
        for j in range(w):
            if g[i][j] == "1":
                n += 1
                st = [(i, j)]
                while st:
                    a, b = st.pop()
                    if 0 <= a < h and 0 <= b < w and g[a][b] == "1":
                        g[a][b] = "0"
                        st += [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
    return n


def _top_words(text, k):
    import re
    from collections import Counter
    c = Counter(re.findall(r"[a-z']+", text.lower()))
    return [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:k]]


def _title(s):
    small = {"a", "an", "the", "of", "and", "in", "on"}
    ws = s.lower().split()
    return " ".join(w if (i and w in small) else w.capitalize() for i, w in enumerate(ws))


def _collatz(n):
    k = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        k += 1
    return k


def _nth_prime(n):
    c, x = 0, 1
    while c < n:
        x += 1
        if all(x % p for p in range(2, int(x ** 0.5) + 1)):
            c += 1
    return x


def _to_base(n, b):
    if n == 0:
        return "0"
    digs, neg, out = "0123456789ABCDEF", n < 0, ""
    n = abs(n)
    while n:
        out = digs[n % b] + out
        n //= b
    return "-" + out if neg else out


def _flatten(x):
    out = []
    for v in x:
        if isinstance(v, list):
            out += _flatten(v)
        else:
            out.append(v)
    return out


def _longest_run(a):
    if not a:
        return 0
    best = cur = 1
    for i in range(1, len(a)):
        cur = cur + 1 if a[i] > a[i - 1] else 1
        best = max(best, cur)
    return best


def _anagram_groups(ws):
    d = {}
    for w in ws:
        d.setdefault("".join(sorted(w)), []).append(w)
    return sorted(sorted(g) for g in d.values())


def _mode(a):
    from collections import Counter
    c = Counter(a)
    m = max(c.values())
    return min(k for k, v in c.items() if v == m)


def _median(a):
    s = sorted(a)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _stairs(n):
    a, b, c = 1, 1, 2
    if n == 0:
        return 1
    if n == 1:
        return 1
    for _ in range(n - 2):
        a, b, c = b, c, a + b + c
    return c


def _caesar(s, k):
    out = ""
    for ch in s:
        if ch.isalpha():
            base = ord("A") if ch.isupper() else ord("a")
            out += chr((ord(ch) - base + k) % 26 + base)
        else:
            out += ch
    return out


def _compress_ranges(a):
    a = sorted(set(a))
    out, i = [], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[j + 1] == a[j] + 1:
            j += 1
        out.append(str(a[i]) if i == j else f"{a[i]}-{a[j]}")
        i = j + 1
    return ",".join(out)


def _valid_ipv4(s):
    p = s.split(".")
    if len(p) != 4:
        return False
    for x in p:
        if not x.isdigit() or (len(x) > 1 and x[0] == "0") or int(x) > 255:
            return False
    return True


def _pascal(n):
    row = [1]
    for _ in range(n):
        row = [1] + [row[i] + row[i + 1] for i in range(len(row) - 1)] + [1]
    return row


def _digital_root(n):
    while n >= 10:
        n = sum(int(c) for c in str(n))
    return n


def _interleave(a, b):
    out = ""
    for i in range(max(len(a), len(b))):
        if i < len(a):
            out += a[i]
        if i < len(b):
            out += b[i]
    return out


def _chunk(a, n):
    return [a[i:i + n] for i in range(0, len(a), n)]


def _rotate(a, k):
    if not a:
        return []
    k %= len(a)
    return a[-k:] + a[:-k] if k else a[:]


def _lcp(ws):
    if not ws:
        return ""
    p = ws[0]
    for w in ws[1:]:
        while not w.startswith(p):
            p = p[:-1]
    return p


def _two_sum(a, t):
    seen = {}
    for i, v in enumerate(a):
        if t - v in seen:
            return [seen[t - v], i]
        seen.setdefault(v, i)
    return []


def _word_wrap(s, w):
    lines, cur = [], ""
    for word in s.split():
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= w:
            cur += " " + word
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _from_roman(s):
    v = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    tot = 0
    for i, c in enumerate(s):
        if i + 1 < len(s) and v[c] < v[s[i + 1]]:
            tot -= v[c]
        else:
            tot += v[c]
    return tot


def _count_bits_range(n):
    return [bin(i).count("1") for i in range(n + 1)]


def _gcd_list(a):
    from math import gcd
    g = 0
    for x in a:
        g = gcd(g, x)
    return g


TASKS: list[Task] = [
    Task("to_roman", "string", "Convert a positive integer (1..3999) to a Roman numeral string using subtractive notation (IV, IX, XL, XC, CD, CM).",
         "def to_roman(n: int) -> str:", _roman, [(3,), (58,), (1994,)], [(4,), (9,), (40,), (90,), (400,), (944,), (3999,), (1,)]),
    Task("from_roman", "string", "Convert a valid Roman numeral string to an integer.",
         "def from_roman(s: str) -> int:", _from_roman, [("III",), ("LVIII",)], [("MCMXCIV",), ("IV",), ("CDXLIV",), ("MMMCMXCIX",), ("XL",)]),
    Task("rle", "string", "Run-length encode a string: each maximal run of the same character becomes <count><char>, e.g. 'aaab' -> '3a1b'. Empty string -> ''.",
         "def rle(s: str) -> str:", _rle, [("aaab",), ("abc",)], [("",), ("aaaaaaaaaaaa",), ("aabbaa",), ("z",), ("1122",)]),
    Task("balanced", "string", "Return True if every bracket in s ((), [], {}) is properly matched and nested. Other characters are ignored.",
         "def balanced(s: str) -> bool:", _balanced, [("([]{})",), ("(]",)], [("",), ("((",), ("a(b[c]d)e",), (")(",), ("{[()()]}",), ("([)]",)]),
    Task("camel_to_snake", "string", "Convert camelCase or PascalCase to snake_case. Acronyms stay together: 'parseHTTPResponse' -> 'parse_http_response', 'HTMLParser' -> 'html_parser'.",
         "def camel_to_snake(s: str) -> str:", _snake, [("helloWorld",), ("parseHTTPResponse",)], [("HTMLParser",), ("simple",), ("getID",), ("XMLHttpRequest",), ("aB",)]),
    Task("version_cmp", "string", "Compare dotted version strings numerically. Return -1 if a < b, 0 if equal, 1 if a > b. Missing parts count as 0 ('1.0' == '1').",
         "def version_cmp(a: str, b: str) -> int:", _version_cmp, [("1.2", "1.10"), ("2.0", "2.0")], [("1.0", "1"), ("1.0.1", "1"), ("10.0", "9.9.9"), ("0.1", "0.01"), ("3.4.5", "3.4.6")]),
    Task("parse_duration", "string", "Parse a duration like '1h30m', '45s', '2h5s' into total seconds. Units h, m, s appear at most once, in any order.",
         "def parse_duration(s: str) -> int:", _duration, [("1h30m",), ("45s",)], [("2h5s",), ("10m",), ("1h1m1s",), ("30s2h",), ("0s",)]),
    Task("add_minutes", "string", "Add m minutes (may be negative or larger than a day) to a 24h time 'HH:MM' and return 'HH:MM' with zero padding.",
         "def add_minutes(t: str, m: int) -> str:", _add_minutes, [("23:50", 20), ("10:00", 5)], [("00:00", -1), ("12:34", 1440), ("01:59", 1), ("05:00", -3000), ("23:59", 1)]),
    Task("title_case", "string", "Title-case a sentence: capitalize every word except the small words a, an, the, of, and, in, on (lowercase), unless the word is first. Collapse whitespace to single spaces.",
         "def title_case(s: str) -> str:", _title, [("the lord of the rings",), ("hello world",)], [("A TALE OF two cities",), ("  war  and peace ",), ("on the road",), ("x",)]),
    Task("caesar", "string", "Shift each letter by k positions in the alphabet (wrap around, keep case, k may be negative or > 26). Non-letters unchanged.",
         "def caesar(s: str, k: int) -> str:", _caesar, [("abc", 1), ("Hello, World!", 3)], [("xyz", 3), ("ABC", -1), ("Zebra", 52), ("a-b", 27), ("", 5)]),
    Task("valid_ipv4", "string", "Return True if s is a valid dotted IPv4 address: four decimal parts 0..255, no leading zeros (except '0' itself), digits only.",
         "def valid_ipv4(s: str) -> bool:", _valid_ipv4, [("192.168.0.1",), ("256.1.1.1",)], [("01.2.3.4",), ("0.0.0.0",), ("1.2.3",), ("1.2.3.4.5",), ("a.b.c.d",), ("255.255.255.255",), ("1..2.3",)]),
    Task("interleave", "string", "Interleave two strings character by character, starting with a; when one runs out append the rest of the other.",
         "def interleave(a: str, b: str) -> str:", _interleave, [("abc", "123"), ("ab", "1234")], [("", "xy"), ("abcd", "1"), ("", ""), ("a", "b")]),
    Task("lcp", "string", "Return the longest common prefix of a list of strings ('' for an empty list).",
         "def lcp(words: list) -> str:", _lcp, [(["flower", "flow", "flight"],), (["dog", "racecar"],)], [([],), (["a"],), (["ab", "abc", "abd"],), (["", "a"],), (["same", "same"],)]),
    Task("word_wrap", "string", "Greedy word wrap: split s on whitespace and pack words into lines of at most w characters (words joined by single spaces). A word longer than w goes on its own line.",
         "def word_wrap(s: str, w: int) -> list:", _word_wrap, [("the quick brown fox", 10), ("a b c", 1)], [("", 5), ("supercalifragilistic is long", 6), ("one two three four five", 9), ("x y", 3)]),
    Task("top_words", "string", "Return the k most frequent words in text (case-insensitive, words are runs of letters and apostrophes). Ties are broken alphabetically.",
         "def top_words(text: str, k: int) -> list:", _top_words, [("b a b c a b", 2), ("Hi hi HI there", 1)], [("x y z", 2), ("It's it's its", 2), ("a, b. a! c? b", 3), ("", 3)]),
    Task("isbn10", "string", "Validate an ISBN-10 (hyphens allowed and ignored). The last char may be 'X' (=10). Valid if sum of (10-i)*digit_i for i=0..9 is divisible by 11.",
         "def isbn10(s: str) -> bool:", _isbn10, [("0-306-40615-2",), ("0306406153",)], [("123456789X",), ("12345678X9",), ("0-306-40615",), ("abcdefghij",), ("3-598-21508-8",)]),
    Task("luhn", "string", "Luhn checksum validation of a number string. Spaces are allowed and ignored; any other non-digit makes it invalid; fewer than 2 digits is invalid.",
         "def luhn(s: str) -> bool:", _luhn, [("4539 3195 0343 6467",), ("8273 1232 7352 0569",)], [("0",), ("059",), ("055-444-285",), ("0000 0",), ("091",)]),
    Task("compress_ranges", "string", "Given integers, return a comma-separated sorted summary where consecutive runs become 'a-b' and duplicates are ignored, e.g. [1,2,3,5] -> '1-3,5'.",
         "def compress_ranges(a: list) -> str:", _compress_ranges, [([1, 2, 3, 5],), ([4],)], [([],), ([3, 1, 2, 2],), ([-2, -1, 0, 5, 6],), ([10, 8],)]),
    Task("collatz", "math", "Return the number of Collatz steps (n -> n/2 if even, else 3n+1) to reach 1 from n >= 1.",
         "def collatz(n: int) -> int:", _collatz, [(1,), (6,)], [(27,), (2,), (97,), (7,)]),
    Task("nth_prime", "math", "Return the n-th prime number (nth_prime(1) == 2).",
         "def nth_prime(n: int) -> int:", _nth_prime, [(1,), (5,)], [(2,), (100,), (1000,), (26,)]),
    Task("to_base", "math", "Convert integer n to a string in base b (2..16), digits 0-9A-F, with a leading '-' for negatives and '0' for zero.",
         "def to_base(n: int, b: int) -> str:", _to_base, [(10, 2), (255, 16)], [(0, 7), (-255, 16), (35, 16), (8, 8), (100, 3)]),
    Task("digital_root", "math", "Repeatedly sum the decimal digits of n >= 0 until one digit remains.",
         "def digital_root(n: int) -> int:", _digital_root, [(16,), (942,)], [(0,), (9,), (999999999999,), (10,)]),
    Task("pascal_row", "math", "Return row n (0-indexed) of Pascal's triangle as a list.",
         "def pascal_row(n: int) -> list:", _pascal, [(0,), (3,)], [(1,), (5,), (10,)]),
    Task("stairs3", "math", "Count the ways to climb n stairs taking 1, 2 or 3 steps at a time (n >= 0, stairs3(0) == 1).",
         "def stairs3(n: int) -> int:", _stairs, [(3,), (4,)], [(0,), (1,), (2,), (10,), (20,)]),
    Task("gcd_list", "math", "Return the greatest common divisor of a list of non-negative integers (0 for an empty list or all zeros).",
         "def gcd_list(a: list) -> int:", _gcd_list, [([12, 18],), ([7, 13],)], [([],), ([0, 0],), ([0, 5],), ([48, 180, 36],)]),
    Task("count_bits", "math", "Return a list whose i-th element is the number of 1 bits in i, for i = 0..n.",
         "def count_bits(n: int) -> list:", _count_bits_range, [(2,), (5,)], [(0,), (16,), (7,)]),
    Task("median", "math", "Return the median of a non-empty list of numbers (mean of the two middle values for even length).",
         "def median(a: list) -> float:", _median, [([3, 1, 2],), ([4, 1, 3, 2],)], [([5],), ([1, 1, 1, 2],), ([-5, 10],), ([7, 3, 9, 1, 5],)]),
    Task("mode_min", "math", "Return the most frequent value in a non-empty list; on ties return the smallest such value.",
         "def mode_min(a: list) -> int:", _mode, [([1, 2, 2, 3],), ([4, 4, 1, 1],)], [([7],), ([3, 1, 2],), ([-1, -1, 2, 2, 0],), ([5, 5, 5, 1, 1, 1, 9],)]),
    Task("merge_intervals", "list", "Merge overlapping intervals (touching ones like [1,2],[2,3] also merge). Return a list of [start, end] sorted by start.",
         "def merge_intervals(iv: list) -> list:", _merge, [([[1, 3], [2, 6], [8, 10]],), ([[1, 4], [4, 5]],)], [([],), ([[5, 6], [1, 2]],), ([[1, 10], [2, 3], [4, 5]],), ([[1, 2], [3, 4], [2, 3]],)]),
    Task("spiral", "list", "Return the elements of a matrix (list of rows, possibly empty or non-square) in clockwise spiral order.",
         "def spiral(m: list) -> list:", _spiral, [([[1, 2], [3, 4]],), ([[1, 2, 3], [4, 5, 6], [7, 8, 9]],)], [([],), ([[1, 2, 3]],), ([[1], [2], [3]],), ([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],)]),
    Task("islands", "list", "Count islands of '1's (4-directionally connected) in a grid given as a list of strings of '0'/'1'.",
         "def islands(g: list) -> int:", _islands, [(["110", "010", "001"],), (["000"],)], [([],), (["1"],), (["101", "010", "101"],), (["1111", "1001", "1111"],)]),
    Task("flatten", "list", "Flatten an arbitrarily nested list of integers into a flat list, preserving order.",
         "def flatten(x: list) -> list:", _flatten, [([1, [2, [3]], 4],), ([],)], [([[[]]],), ([[1, 2], [[3], 4], [[[5]]]],), ([0],)]),
    Task("longest_run", "list", "Return the length of the longest strictly increasing run of consecutive elements (0 for an empty list).",
         "def longest_run(a: list) -> int:", _longest_run, [([1, 2, 0, 3, 4, 5],), ([5, 4],)], [([],), ([1, 1, 1],), ([1, 2, 3, 4],), ([3, 1, 2, 2, 3, 4, 0],)]),
    Task("anagram_groups", "list", "Group words that are anagrams. Return a list of groups, each group sorted, groups sorted lexicographically.",
         "def anagram_groups(ws: list) -> list:", _anagram_groups, [(["eat", "tea", "tan", "ate", "nat", "bat"],), ([],)], [(["a"],), (["ab", "ba", "abc", "cab", "bca", "x"],), (["", ""],)]),
    Task("chunk", "list", "Split a list into consecutive chunks of size n (the last chunk may be shorter).",
         "def chunk(a: list, n: int) -> list:", _chunk, [([1, 2, 3, 4, 5], 2), ([1, 2], 5)], [([], 3), ([1, 2, 3], 1), ([1, 2, 3, 4], 2)]),
    Task("rotate", "list", "Rotate a list right by k positions (k may be negative or larger than the length). Empty list stays empty.",
         "def rotate(a: list, k: int) -> list:", _rotate, [([1, 2, 3, 4], 1), ([1, 2, 3], 0)], [([], 3), ([1, 2, 3], -1), ([1, 2, 3], 10), ([1], 5)]),
    Task("two_sum", "list", "Return indices [i, j] (i < j) of the first pair (by j, then smallest i) of elements summing to t, or [] if none.",
         "def two_sum(a: list, t: int) -> list:", _two_sum, [([2, 7, 11, 15], 9), ([1, 2], 7)], [([3, 3], 6), ([1, 5, 1, 5], 6), ([], 0), ([0, -1, 1], 0)]),
]
