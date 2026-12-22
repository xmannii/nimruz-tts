"""Authored contexts and compositional values. Produce normalization targets only."""
from decimal import Decimal

FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
SMALL = "صفر یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده پانزده شانزده هفده هجده نوزده".split()
TENS = "صفر ده بیست سی چهل پنجاه شصت هفتاد هشتاد نود".split()
HUNDREDS = "صفر صد دویست سیصد چهارصد پانصد ششصد هفتصد هشتصد نهصد".split()
MONTHS = "فروردین اردیبهشت خرداد تیر مرداد شهریور مهر آبان آذر دی بهمن اسفند".split()


def cardinal(n):
    assert type(n) is int and 0 <= n < 10**12
    if n < 20:
        return SMALL[n]
    for divisor, name in [(10**9, "میلیارد"), (10**6, "میلیون"), (1000, "هزار"), (100, ""), (10, "")]:
        a, b = divmod(n, divisor)
        if a:
            if divisor == 10:
                s = TENS[a]
            elif divisor == 100:
                s = HUNDREDS[a]
            else:
                s = name if a == 1 and divisor == 1000 else cardinal(a) + " " + name
            return s + (" و " + cardinal(b) if b else "")


def digits(raw):
    return " ".join(SMALL[int(c)] for c in raw)


def decimal(value):
    # Positional digits after the separator preserve leading and trailing zeros.
    n, frac = value.split(".")
    return ("منفی " if n.startswith("-") else "") + cardinal(abs(int(n))) + " ممیز " + digits(frac)


def cases():
    # Values paired with the interpretation, separate from the sentence contexts.
    for v in [11, 26, 54, 105, 318, 1024, 2025, 3090, 4090, 5090, 12008, 120400]:
        yield "count", str(v), cardinal(v), str(v)
    for v in [980, 3090, 4090, 18050, 75000, 108900, 350060, 725000, 1400500, 5020000, 19087000, 100000000]:
        yield "toman", f"{v:,}".replace(",", "٬") + " تومان", cardinal(v) + " تومان", str(v)
    for v in [9000, 50000, 225000, 309000, 615000, 900000, 1234000, 2510000, 8700000, 10250000, 73200000, 406000000]:
        yield "rial", f"{v:,}".replace(",", "٬") + " ریال", cardinal(v) + " ریال", str(v)
    for val in ["0.05","1.20","2.09","3.75","4.99","8.50","10.01","19.90","32.45","120.80","980.15","1250.50"]:
        usd, cents = divmod(int(Decimal(val) * 100), 100)
        spoken = (cardinal(usd) + " دلار و " if usd else "") + cardinal(cents) + " سنت"
        yield "usd", "$" + val, spoken, val
    for v in ["0.5","1.25","2.04","3.75","5","10","12.5","20","42","60","80","99.9"]:
        yield "percent", v+"٪", (decimal(v) if "." in v else cardinal(int(v))) + " درصد", v
    for v in ["-18","-9.5","-5","-2.8","-0.5","0","1.5","8","16.5","23","32","41.2"]:
        spoken = decimal(v) if "." in v else ("منفی " if v.startswith("-") else "") + cardinal(abs(int(v)))
        yield "temperature", v+"°C", spoken+" درجه سانتی‌گراد", v
    for h, m in [(1,5),(2,30),(4,15),(6,1),(7,45),(8,20),(9,0),(10,55),(11,10),(12,30),(13,2),(14,15),(15,40),(16,35),(17,59),(18,0),(19,25),(20,30),(21,45),(22,8),(23,55)]:
        part = {0:"", 15:" و ربع", 30:" و نیم"}.get(m, " و " + cardinal(m) + " دقیقه")
        yield "clock", "ساعت "+f"{h:02}:{m:02}", "ساعتِ " + cardinal(h) + part, f"{h:02}:{m:02}"
    for m,d in enumerate([2,16,24,14,5,18,29,11,9,20,17,28],1):
        year = [1402,1403,1404,1405][(m-1)%4]
        day = "دومِ" if d == 2 else cardinal(d) + "ِ"
        # Explicit marks select a linked formal reading of calendar phrases.
        yield "date", f"{year:04}/{m:02}/{d:02}", day+" "+MONTHS[m-1]+"ِ "+cardinal(year), f"{year:04}/{m:02}/{d:02}"
    for raw in ["0067","00120","1000","1044","2048","3090","4090","5090","09081","007041","953807","840003"]:
        yield "code", raw, digits(raw), raw
    for raw in ["2060","2070","2080","3050","3060","3070","3080","3090","4060","4070","4080","4090","5070","5080","5090"]:
        yield "gpu", "RTX "+raw, "آر تی ایکس " + cardinal(int(raw[:2]))+" "+cardinal(int(raw[2:])), raw
    for raw in ["0.9","1.0.1","1.2.0","1.10.3","2.0","2.4.1","2.5.12","3.0.8","3.11","4.2.0","5.1","12.4.2"]:
        yield "version", "v"+raw, "وی "+" نقطه ".join(cardinal(int(s)) for s in raw.split(".")), raw
    for raw in ["800","1024","4096","8000","16000","22050","24000","32000","44100","48000","88200","96000"]:
        yield "hz", raw+" Hz", cardinal(int(raw))+" هرتز", raw
    for raw in ["0.8","2.5","4","8","16","24","32","48","64","128","256","512"]:
        yield "size", raw+" GB", (decimal(raw) if "." in raw else cardinal(int(raw)))+" گیگابایت", raw
    for n in [1,2,8,16,20,25,50,80,100,150,300,500]:
        yield "network", str(n)+" Mbps", cardinal(n)+" مگابیت بر ثانیه", str(n)
    for n in [1,5,12,30,60,80,125,250,350,500,750,1500]:
        yield "delay", str(n)+" ms", cardinal(n)+" میلی‌ثانیه", str(n)
    for raw in ["0.1","0.003","0.0045","0.00002","1.05","1.12","2.75","3.1416","4.005","8.031","20.09","100.01"]:
        yield "decimal", raw, decimal(raw), raw
    for raw in ["192.0.2.1","192.0.2.8","192.0.2.17","192.0.2.102","198.51.100.2","198.51.100.71","198.51.100.98","198.51.100.202","203.0.113.3","203.0.113.45","203.0.113.121","203.0.113.250"]:
        yield "ipv4", raw, " نقطه ".join(cardinal(int(s)) for s in raw.split(".")), raw
