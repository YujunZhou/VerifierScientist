"""Optional research-side reproduction of numeric UCI aggregates. No workbook retained."""

from __future__ import annotations

import sqlite3
import urllib.request
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ZIP = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def rows(book):
    strings = []
    with book.open("xl/sharedStrings.xml") as stream:
        for _, item in ET.iterparse(stream):
            if item.tag == NS + "si":
                strings.append("".join(x.text or "" for x in item.iter(NS + "t")))
                item.clear()
    with book.open("xl/worksheets/sheet1.xml") as stream:
        for _, r in ET.iterparse(stream):
            if r.tag != NS + "row":
                continue
            d = {}
            for c in r.iterfind(NS + "c"):
                k = c.attrib["r"][0]
                if k not in "ABDFG":
                    continue
                x = c.findtext(NS + "v")
                d[k] = strings[int(x)] if c.get("t") == "s" else x
            v = tuple(d.get(k) for k in "ABDFG")
            if r.attrib["r"] == "1":
                assert v == (
                    "InvoiceNo",
                    "StockCode",
                    "Quantity",
                    "UnitPrice",
                    "CustomerID",
                )
            else:
                yield v
            r.clear()


def build():
    with urllib.request.urlopen(URL, timeout=120) as src:
        blob = src.read()
    if sha256(blob).hexdigest() != ZIP:
        raise ValueError("unexpected archive")
    groups = [[] for _ in range(6)]
    with (
        ZipFile(BytesIO(blob)) as z,
        ZipFile(BytesIO(z.read("Online Retail.xlsx"))) as b,
    ):
        for inv, sku, q, price, c in rows(b):
            cents = int(
                (Decimal(price) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP)
            )
            groups[int(sha256(inv.encode()).hexdigest(), 16) % 6].append(
                (inv, sku, int(q), cents, c)
            )
    assert sum(map(len, groups)) == 541909
    result = []
    for data in groups:
        customers = defaultdict(set)
        n = quantity = gross = 0
        lines = Counter()
        skus = set()
        for inv, sku, q, cents, c in data:
            if not c or inv.startswith("C") or q <= 0 or cents <= 0:
                continue
            customers[c].add(inv)
            lines[inv] += 1
            skus.add(sku)
            n += 1
            quantity += q
            gross += q * cents
        out = (
            len(lines),
            n,
            len(customers),
            quantity,
            gross,
            sum(len(v) >= 2 for v in customers.values()),
            sum(v >= 5 for v in lines.values()),
            len(skus),
        )
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE items(i TEXT,k TEXT,q INT,p INT,c TEXT)")
        db.executemany("INSERT INTO items VALUES(?,?,?,?,?)", data)
        db.execute(
            "CREATE VIEW t AS SELECT * FROM items WHERE coalesce(c,'')<>'' AND i NOT GLOB 'C*' AND q>0 AND p>0"
        )
        alt = db.execute("""SELECT count(distinct i),count(*),count(distinct c),sum(q),sum(q*p),
        (select count(*) from (select c from t group by c having count(distinct i)>=2)),
        (select count(*) from (select i from t group by i having count(*)>=5)),count(distinct k) FROM t""").fetchone()
        db.close()
        assert alt == out and len(set(out)) == 8 and min(out) > 0
        result.append(out)
    return tuple(result)


if __name__ == "__main__":
    print("AGGREGATES = (")
    for group in build():
        print("    " + repr(group) + ",")
    print(")")
