"""Inverse tests for the spoken values. Independent of structured.py."""
from decimal import Decimal
from pathlib import Path
import ipaddress
import json
import re
import sys

WORDS = "صفر یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده پانزده شانزده هفده هجده نوزده بیست سی چهل پنجاه شصت هفتاد هشتاد نود صد دویست سیصد چهارصد پانصد ششصد هفتصد هشتصد نهصد".split()
NUMBERS = dict(zip(WORDS, [*range(20), *range(20, 100, 10), *range(100, 1000, 100)], strict=True))
MAGNITUDES = {"هزار":1000,"میلیون":10**6,"میلیارد":10**9}
UNITS = {"toman":"تومان", "rial":"ریال", "hz":"هرتز", "network":"مگابیت بر ثانیه",
         "size":"گیگابایت", "percent":"درصد", "temperature":"درجه سانتی‌گراد", "delay":"میلی‌ثانیه"}
RAW_UNITS = {"toman":" تومان", "rial":" ریال", "hz":" Hz", "network":" Mbps",
             "size":" GB", "percent":"٪", "temperature":"°C", "delay":" ms"}
MONTHS = "فروردین اردیبهشت خرداد تیر مرداد شهریور مهر آبان آذر دی بهمن اسفند".split()


def check(test, context):
    if not test:
        raise ValueError(context)


def number(s):
    subtotal = total = 0
    check(s and s.strip()==s, s)
    for t in s.split():
        if t in MAGNITUDES:
            total += (subtotal or 1) * MAGNITUDES[t]
            subtotal = 0
        elif t != "و":
            subtotal += NUMBERS[t]
    return total + subtotal


def dig(s):
    digits = [NUMBERS[t] for t in s.split()]
    check(digits and max(digits) < 10, s)
    return "".join(map(str,digits))


def decode(kind, spoken):
    if kind == "clock":
        check(spoken.startswith("ساعتِ "), spoken)
        text = spoken.removeprefix("ساعتِ ")
        if text.endswith((" دقیقه", " نیم", " ربع")):
            # A compound hour such as 21 already contains a conjunction.
            match = re.match(r"^(بیست و (?:یک|دو|سه)|\S+) و (.+)$", text)
            check(match, spoken)
            hour, rest = match.groups()
        else:
            hour, rest = text, ""
        if rest in ("", "نیم", "ربع"):
            minute = {"":0,"نیم":30,"ربع":15}[rest]
        else:
            check(rest.endswith(" دقیقه"), spoken)
            minute = number(rest.removesuffix(" دقیقه"))
        h = number(hour)
        check(0 <= h < 24 and 0 <= minute < 60, spoken)
        return f"{h:02}:{minute:02}"
    if kind == "date":
        day, month, year = spoken.split("ِ ")
        d = 2 if day == "دوم" else number(day)
        m = MONTHS.index(month)+1
        check(1 <= d <= (31 if m<=6 else 30 if m<12 else 29), spoken)
        return f"{number(year):04}/{m:02}/{d:02}"
    if kind == "usd":
        check(spoken.endswith(" سنت"), spoken)
        dollars, _, cents = spoken.removesuffix(" سنت").rpartition(" دلار و ")
        c = number(cents)
        check(c < 100, spoken)
        return f"{number(dollars) if dollars else 0}.{c:02}"
    if kind in ("ipv4","version"):
        if kind == "version":
            check(spoken.startswith("وی "), spoken)
            spoken = spoken.removeprefix("وی ")
        v = ".".join(str(number(t)) for t in spoken.split(" نقطه "))
        if kind == "ipv4":
            ipaddress.IPv4Address(v)
        return v
    if kind == "code":
        return dig(spoken)
    if kind == "gpu":
        check(spoken.startswith("آر تی ایکس "), spoken)
        a,b = spoken.removeprefix("آر تی ایکس ").split()
        return f"{NUMBERS[a]:02}{NUMBERS[b]:02}"
    if kind in UNITS:
        unit = " " + UNITS[kind]
        check(spoken.endswith(unit), spoken)
        spoken=spoken.removesuffix(unit)
    sign = "-" if spoken.startswith("منفی ") else ""
    integer, marker, fraction = spoken.removeprefix("منفی ").partition(" ممیز ")
    return sign + str(number(integer)) + ("."+dig(fraction) if marker else "")


def verify(row):
    kind,focus = row["task"],row["focus"]
    t, expected, spoken = focus["text"], focus["value"], focus["spoken_fa"]
    check(row["sentence"][:focus["start"]]+spoken+row["sentence"][focus["end"]:]==row["normalized"],row)
    plain = t.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٫","0123456789.")).replace("٬","")
    prefix = {"usd":"$","clock":"ساعت ","gpu":"RTX ","version":"v"}.get(kind, "")
    check(plain==prefix+expected+RAW_UNITS.get(kind,""),row)
    actual = decode(kind,spoken)
    check(actual==expected,(row,actual))
    if kind in {"temperature","percent","decimal","size","usd"}:
        check(Decimal(actual)==Decimal(expected),row)


if __name__ == "__main__":
    src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/"outputs/g2p_v4_authored/structured_norm.jsonl"
    items = [json.loads(s) for s in src.read_text(encoding="utf-8").splitlines()]
    for item in items:
        verify(item)
    print(f"Numerical and unit round trips passed on {len(items)} rows")
