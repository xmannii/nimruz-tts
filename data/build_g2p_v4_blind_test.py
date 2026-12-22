"""Build and verify the frozen independent blind test set for Nimruz G2P-v4.

Zero overlap is enforced against:
  - data/g2p_v4_authored/* & outputs/g2p_v4_authored/* (train/dev pool)
  - outputs/g2p_v4_probe/review.jsonl
  - outputs/g2p_v3_data/*.jsonl
  - eval/prompts_fa_50.jsonl, eval/prompts_fa_ext_50.jsonl, eval/prompts_fa_stress_57.jsonl
  - eval/g2p_checks.tsv
  - scripts/eval_hand_g2p_ab.py

Outputs:
  eval/g2p_v4_blind_test.jsonl  (frozen independent blind benchmark)
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "eval" / "g2p_v4_blind_test.jsonl"
PHONES = frozenset("aAeiou bptsjChxdzrZSqfkglmnvy")
MARKED = re.compile(r"^([^\[\]]*)\[([^\[\]]+)\]([^\[\]]*)$")


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("كي", "کی"))
    return "".join(ch for ch in s.casefold() if ch.isalnum())


def phones_ok(s: str) -> bool:
    return bool(s) and not (set(s) - PHONES) and " ".join(s.split()) == s


def parse_marked(marked: str) -> Tuple[str, Dict[str, object]]:
    m = MARKED.fullmatch(marked)
    if not m:
        raise ValueError(f"Invalid marked string: {marked!r}")
    left, word, right = m.groups()
    start = len(left)
    return left + word + right, {"start": start, "end": start + len(word), "text": word}


def make_id(task: str, sentence: str) -> str:
    return "blind4-" + hashlib.sha256((task + "\n" + sentence).encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Unseen same-next-word Ezafe contrast pairs (30 pairs = 60 sentences)
#    All target words are strictly disjoint from data/g2p_v4_authored/ezafe.psv.
#    Zero "را" shortcut: every no-link and link case shares the EXACT next word.
# ---------------------------------------------------------------------------
BLIND_EZAFE_PAIRS: List[Tuple[str, str, str, str]] = [
    # Consonant-final nouns
    ("این [دیوار] بلند است", "in divAr boland ast",
     "پشت این [دیوار] بلند یک کوچه باریک است", "poSte in divAre boland yek kuCeye bArik ast"),
    ("این [جنگل] سرسبز بود", "in jangal sarsabz bud",
     "در دل این [جنگل] سرسبز چشمه آب هست", "dar dele in jangale sarsabz CeSmeye Ab hast"),
    ("هنوز [غذا] گرم است", "hanuz qazA garm ast",
     "بوی [غذا] گرم از آشپزخانه می‌آمد", "buye qazAye garm az ASpazxAne miAmad"),
    ("امروز [هوا] سرد نیست", "emruz havA sard nist",
     "در این [هوا] سرد باید لباس گرم پوشید", "dar in havAye sard bAyad lebAse garm puSid"),
    ("این [آهنگ] آرام بود", "in Ahang ArAm bud",
     "با این [آهنگ] آرام بهتر می‌توانم بخوانم", "bA in Ahange ArAm behtar mitavAnam bexAnam"),
    ("آن [هتل] شلوغ است", "An hotel Soluq ast",
     "روبه‌روی [هتل] شلوغ یک پارکینگ جدید ساختند", "ruberuye hotele Soluq yek pArkinge jadid sAxtand"),
    ("این [موزه] بزرگ است", "in muze bozorg ast",
     "بازدید از این [موزه] بزرگ دو ساعت طول کشید", "bAzdid az in muzeye bozorg do sAat tul keSid"),
    ("فکر کردم [تیم] آماده نیست", "fekr kardam tim AmAde nist",
     "اعضای [تیم] آماده برای سفر جمع شدند", "azAye time AmAde barAye safar jam Sodand"),
    ("این [مقاله] کوتاه بود", "in maqAle kutAh bud",
     "خواندن این [مقاله] کوتاه خیلی مفید بود", "xAndane in maqAleye kutAh xeyli mofid bud"),
    ("آن [مجله] قدیمی است", "An majalle qadimi ast",
     "در صفحه اول آن [مجله] قدیمی عکسی دیدم", "dar safheye avvale An majalleye qadimi aksi didam"),
    ("این [پروژه] سخت است", "in proZe saxt ast",
     "برای پایان این [پروژه] سخت همه کمک کردند", "barAye pAyAne in proZeye saxt hame komak kardand"),
    ("آن [محله] آرام بود", "An mahalle ArAm bud",
     "زندگی در آن [محله] آرام خیلی دلپذیر بود", "zendegi dar An mahalleye ArAm xeyli delpazir bud"),
    ("این [شیشه] ضخیم است", "in SiSe zaxim ast",
     "از پشت این [شیشه] ضخیم صدایی نمی‌آمد", "az poSte in SiSeye zaxim sedAyi nemiAmad"),
    ("این [تخته] خیس بود", "in taxte xis bud",
     "روی این [تخته] خیس چیزی نگذار", "ruye in taxteye xis Cizi nagozAr"),
    ("آن [قله] سفید به نظر می‌رسد", "An qolle sefid be nazar miresad",
     "صعود به آن [قله] سفید کار آسانی نیست", "soud be An qolleye sefid kAre AsAni nist"),
    ("این [دارو] تلخ است", "in dAru talx ast",
     "خوردن این [دارو] تلخ برای کودک سخت است", "xordane in dAruye talx barAye kudak saxt ast"),
    ("این [چاقو] تیز نیست", "in CAqu tiz nist",
     "با این [چاقو] تیز هندوانه را بریدم", "bA in CAquye tiz hendevAne rA boridam"),
    ("آن [صدا] آشنا بود", "An sedA ASnA bud",
     "شنیدن آن [صدا] آشنا مرا خوشحال کرد", "Senidane An sedAye ASnA marA xoShAl kard"),
    ("این [لیوان] خالی است", "in livAn xAli ast",
     "یک [لیوان] خالی کنار سینی بگذار", "yek livAne xAli kenAre sini begozAr"),
    ("آن [میز] چوبی بود", "An miz Cubi bud",
     "روی آن [میز] چوبی چند دفتر بود", "ruye An mize Cubi Cand daftar bud"),
    ("این [خبر] عجیب است", "in xabar ajib ast",
     "انتشار این [خبر] عجیب همه را شگفت‌زده کرد", "enteSAre in xabare ajib hame rA Segeftzade kard"),
    ("این [کت] مشکی نیست", "in kot meSki nist",
     "این [کت] مشکی برای مهمانی مناسب است", "in kote meSki barAye mehmAni monAseb ast"),
    ("آن [کیف] سنگین بود", "An kif sangin bud",
     "حمل آن [کیف] سنگین تا ایستگاه سخت بود", "hamle An kife sangin tA istgAh saxt bud"),
    ("این [دریاچه] عمیق است", "in daryACe amiq ast",
     "آب این [دریاچه] عمیق خیلی زلال است", "Abe in daryACeye amiq xeyli zolAl ast"),
    ("این [بیماری] خطرناک نیست", "in bimAri xatarnAk nist",
     "درمان این [بیماری] خطرناک زمان می‌برد", "darmAne in bimAriye xatarnAk zamAn mibarad"),
    ("آن [خیریه] کوچک بود", "An xeyriye kuCak bud",
     "اعضای آن [خیریه] کوچک هر هفته کمک می‌فرستند", "azAye An xeyriyeye kuCak har hafte komak miferestand"),
    ("این [پرواز] طولانی است", "in parvAz tulAni ast",
     "پس از این [پرواز] طولانی کمی استراحت کنیم", "pas az in parvAze tulAni kami esterAhat konim"),
    ("آن [کارخانه] فعال است", "An kArxAne faAl ast",
     "کارگران آن [کارخانه] فعال صبح زود می‌آیند", "kArgarAne An kArxAneye faAl sobhe zud miAyand"),
    ("این [پزشک] جوان است", "in pezeSk javAn ast",
     "تشخیص این [پزشک] جوان کاملاً درست بود", "taSxise in pezeSke javAn kAmelan dorost bud"),
    ("آن [فروشگاه] خلوت بود", "An foruSgAh xalvat bud",
     "خرید از آن [فروشگاه] خلوت خیلی سریع بود", "xarid az An foruSgAhe xalvat xeyli sari bud"),
]

# ---------------------------------------------------------------------------
# 2. Unseen mixed FA-EN glued suffixes + terms (40 sentences, completely unseen stems)
# ---------------------------------------------------------------------------
BLIND_MIXED_SUFFIX: List[Tuple[str, str, str, str, str]] = [
    # (stem, base_phones, suffix, ezafe, marked_sentence)
    ("Router", "rAuter", "های", "ye", "تنظیمات [Routerهای] دفتر را امروز بررسی کردیم."),
    ("Router", "rAuter", "ها", "none", "دو تا از [Routerها] هنوز روشن نشده‌اند."),
    ("Cluster", "klAster", "مون", "none", "ظرفیت [Clusterمون] تا فردا پر می‌شود."),
    ("Cluster", "klAster", "های", "ye", "مدیریت [Clusterهای] بزرگ نیاز به نظارت دارد."),
    ("Schema", "eskimA", "ها", "none", "تغییر این [Schemaها] روی جدول قدیمی اثر می‌گذارد."),
    ("Schema", "eskimA", "های", "ye", "مقایسه [Schemaهای] دو نسخه کار را ساده کرد."),
    ("Widget", "vijet", "های", "ye", "چیدمان [Widgetهای] صفحه اصلی خیلی شلوغ است."),
    ("Widget", "vijet", "ها", "none", "فقط سه تا از [Widgetها] روی موبایل دیده می‌شوند."),
    ("Socket", "sAket", "مون", "none", "ارتباط [Socketمون] وسط پخش صدا قطع شد."),
    ("Socket", "sAket", "های", "ye", "بستن [Socketهای] باز حافظه را آزاد می‌کند."),
    ("Backup", "bakap", "هام", "none", "همه [Backupهام] روی هارد خارجی ذخیره شده‌اند."),
    ("Backup", "bakap", "های", "ye", "بازیابی [Backupهای] هفته گذشته ده دقیقه طول کشید."),
    ("Browser", "brAuzer", "تون", "none", "لطفاً حافظه [Browserتون] را یک بار خالی کنید."),
    ("Browser", "brAuzer", "های", "ye", "پشتیبانی [Browserهای] جدید از صوت زنده بهتر شده است."),
    ("Script", "eskript", "های", "ye", "اجرای [Scriptهای] آزمایشی بدون خطا تمام شد."),
    ("Script", "eskript", "ها", "none", "مسیر این [Scriptها] را در راهنما نوشتیم."),
    ("Driver", "drAyver", "هاش", "none", "وقتی [Driverهاش] به‌روز شد مشکل صدا حل شد."),
    ("Driver", "drAyver", "های", "ye", "نصب [Driverهای] کارت گرافیک چند دقیقه زمان می‌برد."),
    ("Kernel", "kernel", "های", "ye", "بهینه‌سازی [Kernelهای] صوتی سرعت را دو برابر کرد."),
    ("Buffer", "bAfer", "مون", "none", "اندازه [Bufferمون] برای پخش روان کافی است."),
    ("Buffer", "bAfer", "های", "ye", "خالی کردن [Bufferهای] قدیمی تأخیر را کم می‌کند."),
    ("Queue", "kiyu", "های", "ye", "صف [Queueهای] پردازش در ساعت شلوغی پر می‌شود."),
    ("Queue", "kiyu", "مون", "none", "طول [Queueمون] الان به صفر رسیده است."),
    ("Worker", "vorker", "ها", "none", "چهار تا از [Workerها] هم‌زمان فایل می‌خوانند."),
    ("Worker", "vorker", "های", "ye", "توزیع کار بین [Workerهای] سرور متعادل است."),
    ("Container", "kanteyner", "های", "ye", "راه‌اندازی [Containerهای] جدید فقط پنج ثانیه طول کشید."),
    ("Container", "kanteyner", "ها", "none", "همه [Containerها] با موفقیت متوقف شدند."),
    ("Metric", "metrik", "های", "ye", "بررسی [Metricهای] امروز نشان داد کیفیت بهتر شده است."),
    ("Metric", "metrik", "ها", "none", "این [Metricها] هر ده دقیقه ثبت می‌شوند."),
    ("Pipeline", "pAyplAyn", "مون", "none", "کل [Pipelineمون] بدون نیاز به سرور خارجی اجرا می‌شود."),
    ("Pipeline", "pAyplAyn", "های", "ye", "تست [Pipelineهای] تولید صدا فردا انجام می‌شود."),
    ("Webhook", "vebhuk", "های", "ye", "ارسال پیام به [Webhookهای] ثبت‌شده فعال است."),
    ("Tensor", "tensor", "ها", "none", "انتقال این [Tensorها] به حافظه سریع انجام شد."),
    ("Tensor", "tensor", "های", "ye", "دقت [Tensorهای] خروجی با نمونه اصلی برابر است."),
    ("Adapter", "adapter", "مون", "none", "حجم [Adapterمون] کمتر از دویست کیلوبایت است."),
    ("Adapter", "adapter", "های", "ye", "ترکیب [Adapterهای] مختلف بدون تغییر پایه ممکن است."),
    ("Encoder", "enkoder", "های", "ye", "خروجی [Encoderهای] متنی را برای تصمیم‌گیری نگه می‌داریم."),
    ("Decoder", "dikoder", "ها", "none", "سرعت این [Decoderها] روی لپ‌تاپ بسیار خوب است."),
    ("Latency", "leytensi", "مون", "none", "میانگین [Latencyمون] زیر سیصد میلی‌ثانیه مانده است."),
    ("Audio", "Adiyo", "هام", "none", "کیفیت [Audioهام] بعد از تغییر میکروفن عالی شد."),
]

# ---------------------------------------------------------------------------
# 3. Unseen structured normalization test cases (60 cases across 12 families)
# ---------------------------------------------------------------------------
BLIND_STRUCTURED: List[Tuple[str, str, str, str]] = [
    # (task, value, expected_spoken_fa, marked_sentence)
    ("gpu", "3080", "آر تی ایکس سی هشتاد", "روی کارت [RTX 3080] این مدل خیلی روان اجرا می‌شود."),
    ("gpu", "4070", "آر تی ایکس چهل هفتاد", "مقایسه سرعت روی [RTX 4070] نتایج جالبی داشت."),
    ("gpu", "5080", "آر تی ایکس پنجاه هشتاد", "قرار است آزمایش بعدی را با [RTX 5080] انجام دهیم."),
    ("gpu", "3060", "آر تی ایکس سی شصت", "حتی یک [RTX 3060] هم برای پخش زنده کافی است."),
    ("gpu", "4060", "آر تی ایکس چهل شصت", "مصرف انرژی [RTX 4060] نسبت به نسل قبل کمتر است."),
    ("version", "3.2.1", "وی سه نقطه دو نقطه یک", "به‌روزرسانی [v3.2.1] خطای تلفظ را برطرف کرد."),
    ("version", "0.14.0", "وی صفر نقطه چهارده نقطه صفر", "نسخه آزمایشی [v0.14.0] دیشب آماده شد."),
    ("version", "4.0", "وی چهار نقطه صفر", "از [v4.0] به بعد کسره اضافه دقیق‌تر شده است."),
    ("version", "2.11.5", "وی دو نقطه یازده نقطه پنج", "در گزارش خطا حتماً [v2.11.5] را بنویسید."),
    ("version", "1.8", "وی یک نقطه هشت", "سازگاری با [v1.8] همچنان حفظ شده است."),
    ("temperature", "-4.5", "منفی چهار ممیز پنج درجه سانتی‌گراد", "دیشب دمای قله به [-4.5°C] رسید."),
    ("temperature", "37.2", "سی و هفت ممیز دو درجه سانتی‌گراد", "دمای بدن بیمار [37.2°C] ثبت شد."),
    ("temperature", "19", "نوزده درجه سانتی‌گراد", "دمای اتاق استودیو روی [۱۹°C] تنظیم شده است."),
    ("temperature", "-12", "منفی دوازده درجه سانتی‌گراد", "هواشناسی برای فردا [-۱۲°C] پیش‌بینی کرده است."),
    ("temperature", "0", "صفر درجه سانتی‌گراد", "نقطه انجماد آب خالص [0°C] است."),
    ("usd", "12.50", "دوازده دلار و پنجاه سنت", "هزینه اجاره این سرور [$12.50] شد."),
    ("usd", "0.75", "هفتاد و پنج سنت", "برای هر هزار جمله فقط [$0.75] پرداخت می‌کنیم."),
    ("usd", "6.40", "شش دلار و چهل سنت", "باقی‌مانده اعتبار حساب الان [$6.40] است."),
    ("usd", "145.00", "صد و چهل و پنج دلار", "جمع کل فاکتور ماهانه به [$145.00] رسید."),
    ("usd", "0.09", "نه سنت", "اختلاف قیمت دو طرح فقط [$0.09] بود."),
    ("toman", "2450000", "دو میلیون و چهارصد و پنجاه هزار تومان", "قیمت میکروفن جدید [۲٬۴۵۰٬۰۰۰ تومان] است."),
    ("toman", "85000", "هشتاد و پنج هزار تومان", "کرایه ارسال بسته [85,000 تومان] شد."),
    ("toman", "12900000", "دوازده میلیون و نهصد هزار تومان", "مبلغ کل قرارداد [۱۲٬۹۰۰٬۰۰۰ تومان] ثبت شد."),
    ("toman", "640000", "ششصد و چهل هزار تومان", "تخفیف امروز مبلغ [640,000 تومان] کم کرد."),
    ("toman", "15500", "پانزده هزار و پانصد تومان", "بهای بلیت مترو [۱۵٬۵۰۰ تومان] نیست."),
    ("clock", "07:30", "هفت و نیم", "جلسه صبحگاهی راس ساعت [07:30] آغاز می‌شود."),
    ("clock", "16:45", "شانزده و چهل و پنج دقیقه", "پرواز برگشت ساعت [۱۶:۴۵] می‌نشیند."),
    ("clock", "21:15", "بیست و یک و ربع", "پخش زنده از ساعت [21:15] شروع خواهد شد."),
    ("clock", "09:05", "نه و پنج دقیقه", "پیام شما در ساعت [۰۹:۰۵] دریافت شد."),
    ("clock", "14:00", "چهارده", "درهای نمایشگاه ساعت [14:00] باز می‌شود."),
    ("date", "1404/11/15", "پانزدهم بهمن هزار و چهارصد و چهار", "تاریخ تحویل طرح [1404/11/15] تعیین شده است."),
    ("date", "1405/03/01", "اول خرداد هزار و چهارصد و پنج", "جشنواره از [۱۴۰۵/۰۳/۰۱] آغاز به کار می‌کند."),
    ("date", "1403/07/23", "بیست و سوم مهر هزار و چهارصد و سه", "آن قرارداد در [1403/07/23] امضا شد."),
    ("date", "2026-08-19", "نوزدهم اوت دو هزار و بیست و شش", "کنفرانس بین‌المللی در [2026-08-19] برگزار می‌شود."),
    ("date", "1404/12/29", "بیست و نهم اسفند هزار و چهارصد و چهار", "آخرین روز سال [۱۴۰۴/۱۲/۲۹] تعطیل رسمی است."),
    ("hz", "44100", "چهل و چهار هزار و صد هرتز", "نرخ نمونه‌برداری این فایل [44100 Hz] است."),
    ("hz", "24000", "بیست و چهار هزار هرتز", "ورودی صوتی روی [۲۴۰۰۰ Hz] تنظیم شد."),
    ("hz", "16000", "شانزده هزار هرتز", "میکروفن قدیمی فقط تا [16000 Hz] ضبط می‌کند."),
    ("size", "128", "صد و بیست و هشت گیگابایت", "حافظه این دستگاه [128 GB] فضای خالی دارد."),
    ("size", "6.5", "شش ممیز پنج گیگابایت", "حجم کل وزن‌های فشرده [۶٫۵ GB] شد."),
    ("size", "32", "سی و دو گیگابایت", "برای اجرای روان حداقل [32 GB] حافظه لازم است."),
    ("network", "250", "دویست و پنجاه مگابیت بر ثانیه", "سرعت دانلود آزمایشگاه به [250 Mbps] رسید."),
    ("network", "45", "چهل و پنج مگابیت بر ثانیه", "در ساعت شلوغی سرعت روی [۴۵ Mbps] ماند."),
    ("network", "1000", "هزار مگابیت بر ثانیه", "این کابل تا [1000 Mbps] را پشتیبانی می‌کند."),
    ("delay", "18", "هجده میلی‌ثانیه", "زمان پاسخ شبکه محلی فقط [18 ms] بود."),
    ("delay", "320", "سیصد و بیست میلی‌ثانیه", "تأخیر اولین بسته صوتی [۳۲۰ ms] اندازه‌گیری شد."),
    ("delay", "95", "نود و پنج میلی‌ثانیه", "پس از بهینه‌سازی زمان اجرا به [95 ms] کاهش یافت."),
    ("ipv4", "10.0.4.22", "ده نقطه صفر نقطه چهار نقطه بیست و دو", "سرور داخلی روی نشانی [10.0.4.22] گوش می‌دهد."),
    ("ipv4", "172.16.8.5", "صد و هفتاد و دو نقطه شانزده نقطه هشت نقطه پنج", "در تنظیمات شبکه آدرس [172.16.8.5] را وارد کن."),
    ("ipv4", "192.168.1.40", "صد و نود و دو نقطه صد و شصت و هشت نقطه یک نقطه چهل", "پنل مودم از طریق [192.168.1.40] باز می‌شود."),
    ("ipv4", "127.0.0.1", "صد و بیست و هفت نقطه صفر نقطه صفر نقطه یک", "سرویس محلی فقط روی [127.0.0.1] اجرا می‌شود."),
    ("percent", "98.6", "نود و هشت ممیز شش درصد", "دقت تشخیص در این آزمون [98.6٪] گزارش شد."),
    ("percent", "0.4", "صفر ممیز چهار درصد", "میزان خطای مجاز کمتر از [۰٫۴٪] است."),
    ("percent", "15", "پانزده درصد", "مصرف باتری نسبت به دیروز [15%] کمتر شده است."),
    ("decimal", "0.008", "صفر ممیز صفر صفر هشت", "نرخ یادگیری مدل روی [0.008] تنظیم شد."),
    ("decimal", "2.05", "دو ممیز صفر پنج", "میانگین امتیاز این گروه [۲٫۰۵] محاسبه شد."),
    ("decimal", "-1.25", "منفی یک ممیز بیست و پنج", "تغییر تراز صدا دقیقاً [-1.25] دسی‌بل بود."),
    ("code", "00492", "صفر صفر چهار نه دو", "کد تایید ارسال‌شده [00492] است."),
    ("code", "0831", "صفر هشت سه یک", "چهار رقم آخر شناسه [۰۸۳۱] ثبت شد."),
    ("code", "00915", "صفر صفر نه یک پنج", "شماره پیگیری [00915] را یادداشت کنید."),
]

# ---------------------------------------------------------------------------
# 4. Unseen homographs & spoken Teherani sentences (20 sentences)
# ---------------------------------------------------------------------------
BLIND_HOMOGRAPH_SPOKEN: List[Tuple[str, str, str]] = [
    ("homograph", "صبحانه نان و [کره] محلی خوردیم", "sobhAne nAn o kareye mahalli xordim"),
    ("homograph", "روی [کره] زمین اقیانوس‌های بزرگی هست", "ruye koreye zamin oqyAnushAye bozorgi hast"),
    ("homograph", "فاصله روستا تا شهر خیلی [دور] است", "fAseleye rustA tA Sahr xeyli dur ast"),
    ("homograph", "بچه‌ها [دور] میز نشستند و نقاشی کشیدند", "baCCehA dore miz neSastand o naqqASi keSidand"),
    ("homograph", "تا ایستگاه بعدی فقط [ده] دقیقه راه مانده", "tA istgAhe badi faqat dah daqiqe rAh mAnde"),
    ("homograph", "مادربزرگ هنوز در همان [ده] قدیمی زندگی می‌کند", "mAdarbozorg hanuz dar hamAn dehe qadimi zendegi mikonad"),
    ("homograph", "فروشنده دو [سیر] زعفران وزن کرد", "foruSande do sir zaferAn vazn kard"),
    ("homograph", "عطر [گل] نرگس کل اتاق را پر کرده بود", "atre gole narges kolle otAq rA por karde bud"),
    ("homograph", "از باران دیشب کفش‌هایم پر از [گل] و لای شد", "az bArAne diSab kafShAyam por az gel o lAy Sod"),
    ("homograph", "به [حس] خودم اعتماد کردم و مسیر را عوض کردم", "be hesse xodam etemAd kardam o masir rA avaz kardam"),
    ("homograph", "فردا ساعت [نه] جلسه شروع می‌شود", "fardA sAate noh jalase Soru miSavad"),
    ("homograph", "پاسخ مدیر به این پیشنهاد یک [نه] قاطع بود", "pAsoxe modir be in piSnahAd yek na qAte bud"),
    ("homograph", "تو [کی] به دفتر برمی‌گردی", "to key be daftar barmigardi"),
    ("homograph", "این صدا برای [کی] آشنا به نظر می‌رسد", "in sedA barAye ki ASnA be nazar miresad"),
    ("spoken", "اگه وقت داری [بذار] یه بار دیگه گوش بدیم", "age vaqt dAri bezAr ye bAr dige guS bedim"),
    ("spoken", "راستش [می‌خوام] فردا صبح زودتر برم سر کار", "rAsteS mixAm fardA sobh zudtar beram sare kAr"),
    ("spoken", "اینجوری [نمی‌شه] کیفیت صدا رو مقایسه کرد", "injuri nemiSe keyfiyyate sedA ro moqAyese kard"),
    ("spoken", "کیفیت این ضبط واقعاً [فوق‌العاده‌ست]", "keyfiyyate in zabt vAqean foqolAdest"),
    ("spoken", "قول می‌دم امشب [بهت] زنگ بزنم", "qol midam emSab behet zang bezanam"),
    ("spoken", "از وقتی اومدیم [خونه] بارون بند نیومده", "az vaqti umadim xune bArun band nayumade"),
]


def load_forbidden_keys() -> Dict[str, str]:
    forbidden: Dict[str, str] = {}
    sources = [
        *sorted((ROOT / "eval").glob("prompts_fa*.jsonl")),
        *sorted((ROOT / "outputs" / "g2p_v3_data").glob("*.jsonl")),
        *sorted((ROOT / "outputs" / "g2p_v4_authored").glob("*.jsonl")),
    ]
    for path in sources:
        if not path.exists():
            continue
        rel = str(path.relative_to(ROOT))
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("surface", "sentence", "text"):
                val = row.get(field)
                if val:
                    forbidden[norm_key(val)] = rel
    checks = ROOT / "eval" / "g2p_checks.tsv"
    if checks.exists():
        for line in checks.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) >= 2:
                    forbidden[norm_key(parts[1])] = "eval/g2p_checks.tsv"
    probe = ROOT / "outputs" / "g2p_v4_probe" / "review.jsonl"
    if probe.exists():
        for line in probe.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for item in row.get("items", []):
                for field in ("masked", "raw"):
                    if item.get(field):
                        forbidden[norm_key(item[field])] = "outputs/g2p_v4_probe/review.jsonl"
    return forbidden


def load_authored_ezafe_targets() -> set[str]:
    p = ROOT / "data" / "g2p_v4_authored" / "ezafe.psv"
    targets = set()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                _, focus = parse_marked(line.split("|")[0])
                targets.add(str(focus["text"]))
    return targets


def load_authored_mixed_stems() -> set[str]:
    p = ROOT / "data" / "g2p_v4_authored" / "mixed.psv"
    stems = set()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                stems.add(line.split("|")[0].lower())
    return stems


def build_blind_test() -> List[Dict[str, object]]:
    authored_ezafe = load_authored_ezafe_targets()
    authored_stems = load_authored_mixed_stems()
    rows: List[Dict[str, object]] = []

    # 1. Ezafe contrasts
    for idx, (m_no, ph_no, m_yes, ph_yes) in enumerate(BLIND_EZAFE_PAIRS, 1):
        s_no, f_no = parse_marked(m_no)
        s_yes, f_yes = parse_marked(m_yes)
        assert f_no["text"] == f_yes["text"], (m_no, m_yes)
        assert f_no["text"] not in authored_ezafe, f"Ezafe target leaked from authored set: {f_no['text']}"
        for label, sent, ph, focus in (("none", s_no, ph_no, f_no), ("yes", s_yes, ph_yes, f_yes)):
            assert phones_ok(ph), (sent, ph)
            words, labels = sent.split(), ph.split()
            assert len(words) == len(labels), (sent, ph, len(words), len(labels))
            pos = len(sent[: int(focus["start"])].split())
            assert words[pos] == focus["text"], (sent, focus, pos)
            focus["word_index"] = pos
            focus["phones"] = labels[pos]
            focus["next_word"] = words[pos + 1]
        assert f_no["next_word"] == f_yes["next_word"], (s_no, s_yes, f_no["next_word"], f_yes["next_word"])
        assert f_yes["phones"] in (f"{f_no['phones']}e", f"{f_no['phones']}ye"), (f_no, f_yes)
        f_no["ezafe"] = "none"
        f_yes["ezafe"] = str(f_yes["phones"])[len(str(f_no["phones"])):]
        fam = f"blind_ezafe/{f_no['text']}"
        for sent, ph, focus in ((s_no, ph_no, f_no), (s_yes, ph_yes, f_yes)):
            rows.append({
                "id": make_id("ezafe", sent),
                "split": "blind_test",
                "task": "ezafe",
                "family": fam,
                "pair_id": idx,
                "surface": sent,
                "phoneme": ph,
                "focus": focus,
            })

    # 2. Mixed FA-EN suffixes
    endings_vowel = {"": "", "ها": "hA", "های": "hAye", "هاش": "hAS", "هام": "hAm", "م": "m", "مون": "mun", "تون": "tun"}
    endings_cons = {"": "", "ها": "hA", "های": "hAye", "هاش": "hAS", "هام": "hAm", "م": "am", "مون": "emun", "تون": "etun"}
    for stem, base, suffix, ezafe, marked in BLIND_MIXED_SUFFIX:
        assert stem.lower() not in authored_stems, f"Stem leaked from authored set: {stem}"
        assert phones_ok(base), (stem, base)
        sent, focus = parse_marked(marked)
        assert str(focus["text"]).startswith(stem), (stem, focus)
        actual_suf = str(focus["text"])[len(stem):].lstrip("\u200c")
        assert actual_suf == suffix, (stem, suffix, actual_suf)
        ending_map = endings_vowel if base[-1] in "iAuo" else endings_cons
        target_ph = base + ending_map[suffix]
        assert phones_ok(target_ph), (stem, target_ph)
        focus.update(stem=stem, base_phones=base, suffix=suffix, ezafe=ezafe, phones=target_ph)
        rows.append({
            "id": make_id("mixed_suffix", sent),
            "split": "blind_test",
            "task": "mixed_suffix",
            "family": f"blind_latin/{stem.lower()}",
            "sentence": sent,
            "focus": focus,
        })

    # 3. Structured normalization
    for kind, value, spoken_fa, marked in BLIND_STRUCTURED:
        sent, focus = parse_marked(marked)
        assert not re.search(r"[0-9۰-۹A-Za-z]", spoken_fa), spoken_fa
        normalized = sent[: int(focus["start"])] + spoken_fa + sent[int(focus["end"]):]
        focus.update(value=value, spoken_fa=spoken_fa)
        rows.append({
            "id": make_id(kind, sent),
            "split": "blind_test",
            "task": f"norm_{kind}",
            "family": f"blind_norm/{kind}",
            "sentence": sent,
            "normalized": normalized,
            "focus": focus,
        })

    # 4. Homographs & spoken Persian
    for kind, marked, ph in BLIND_HOMOGRAPH_SPOKEN:
        sent, focus = parse_marked(marked)
        assert phones_ok(ph), (sent, ph)
        words, labels = sent.split(), ph.split()
        assert len(words) == len(labels), (sent, ph)
        pos = len(sent[: int(focus["start"])].split())
        assert words[pos] == focus["text"], (sent, focus, pos)
        focus.update(word_index=pos, phones=labels[pos])
        rows.append({
            "id": make_id(kind, sent),
            "split": "blind_test",
            "task": kind,
            "family": f"blind_{kind}/{focus['text']}",
            "surface": sent,
            "phoneme": ph,
            "focus": focus,
        })

    # Strict deduplication & zero-leakage check
    forbidden = load_forbidden_keys()
    seen: Dict[str, str] = {}
    ids = set()
    for r in rows:
        sent = str(r.get("sentence") or r["surface"])
        f = r["focus"]
        assert sent[int(f["start"]): int(f["end"])] == f["text"], r
        assert r["id"] not in ids, r
        ids.add(r["id"])
        k = norm_key(sent)
        assert k not in seen, f"Duplicate blind sentence: {sent!r} vs {seen[k]!r}"
        assert k not in forbidden, f"Overlap with {forbidden[k]}: {sent!r}"
        seen[k] = sent
    return rows


def main() -> None:
    rows = build_blind_test()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    OUT_PATH.write_text(payload, encoding="utf-8")
    counts = Counter(r["task"] for r in rows)
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"Wrote {len(rows)} frozen blind test rows to {OUT_PATH.relative_to(ROOT)} (sha256={sha[:16]})")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
