"""Conservative Iranian Persian readings in Negara's ASCII alphabet."""
import re

# Only include stems whose written endings distinguish colloquial and formal forms.
# Each row lists the first, second and third persons, singular then plural.
_FORMS = {
    "خوام خوای خواد خوایم خواین خوان": "xAm xAy xAd xAym xAyn xAn",
    "تونم تونی تونه تونیم تونین تونن": "tunam tuni tune tunim tunin tunan",
    "دونم دونی دونه دونیم دونین دونن": "dunam duni dune dunim dunin dunan",
    "رم ری ره ریم رین رن": "ram ri re rim rin ran",
    "شم شی شه شیم شین شن": "Sam Si Se Sim Sin San",
    "گم گی گه گیم گین گن": "gam gi ge gim gin gan",
    "دم دی ده دیم دین دن": "dam di de dim din dan",
    "کنم کنی کنه کنیم کنین کنن": "konam koni kone konim konin konan",
    "زنم زنی زنه زنیم زنین زنن": "zanam zani zane zanim zanin zanan",
    "شنوم شنوی شنود شنوه شنویم شنوید شنوین شنوند شنون": "Snavam Snavi Snavad Snave Snavim Snavid Snavin Snavand Snavan",
    "ام ای اد ایم این ان": "yAm yAy yAd yAym yAyn yAn",
}
VERBS = {}
for written, spoken in _FORMS.items():
    for suffix, sound in zip(written.split(), spoken.split(), strict=True):
        for prefix, ph in (("می", "mi"), ("نمی", "nemi")):
            VERBS[prefix + "‌" + suffix] = ph + sound
            # Avoid ambiguous bare spellings such as میان and میری.
            if suffix not in {"ان", "این", "دین", "ام", "ای", "اد", "ده", "ری", "رم", "کنم", "کنن", "شن"}:
                VERBS[prefix + suffix] = ph + sound

VERBS.update({"میام": "miyAm", "میای": "miyAy", "نمیام": "nemiyAm", "نمیای": "nemiyAy",
              "میاد": "miyAd", "نمیاد": "nemiyAd", "می‌آد": "miyAd", "نمی‌آد": "nemiyAd"})
SPACED_VERB = re.compile(r"(?<![\w‌])(ن?می) +([آ-ی]+)(?![\w‌])")


def join_verbs(text: str) -> str:
    def replace(m):
        word = "‌".join(m.groups())
        return word if word in VERBS else m[0]
    return SPACED_VERB.sub(replace, text)


# Unambiguous explicit vowel marks take precedence over contextual guesses.
VOCALIZED = {
    "گُل": "gol", "گِل": "gel", "کِرم": "kerm", "کَرَم": "karam",
    "کَرم": "karam", "کَرِه": "kare", "کُرِه": "kore", "کُره": "kore",
    "مَرد": "mard", "مُرد": "mord", "عَلَم": "alam", "عِلم": "elm",
    "سِفر": "sefr", "صِفر": "sefr", "سَفَر": "safar", "کِتاب": "ketAb",
    "بُرد": "bord", "بَرد": "bard", "شِکَر": "Sekar", "شُکر": "Sokr",
    "اَت": "at",
}
# Exact repairs only. Do not globally remove final e (often an Ezafe).
REPAIRS = {
    ("آقای", "AghAye"): "AqAye", ("شورای", "SorAye"): "SurAye",
    ("جامعه", "jAmeyeeye"): "jAmeeye", ("منافع", "manAfeyeye"): "manAfee",
    ("برای", "barAyeye"): "barAye", ("به‌ویژه", "bevizhe"): "beviZe",
    ("می‌شود", "mishavad"): "miSavad", ("نشه", "nashe"): "naSe",
    ("بخوای", "bekhAy"): "bexAy", ("کنی", "kani"): "koni",
    ("اونم", "ounam"): "unam", ("اونجاها", "ounjAhA"): "unjAhA",
    ("اونچه", "ounCe"): "unCe", ("اونیه", "ouniye"): "uniye",
    ("به", "bah"): "be", ("را", "ra"): "rA", ("دیگه", "digar"): "dige",
    ("داره", "dAra"): "dAre", ("کردم", "kardamam"): "kardam",
    ("شروع", "Soruyeye"): "Sorue", ("مدافع", "modAfeyeye"): "modAfee",
    ("درس", "darsad"): "dars", ("دربارهٔ", "darbAreyeye"): "darbAreye",
    ("مصدق", "masdaq"): "mosaddeq", ("مصدق", "mosaddaq"): "mosaddeq",
    ("آقایی", "AghAyi"): "AqAyi", ("آشنایی", "AshenAi"): "ASenAyi",
    ("کوشیده", "kushide"): "kuSide", ("پوشیده", "pushide"): "puSide",
    ("ویژه", "vizhe"): "viZe", ("همونقدر", "hamunghadr"): "hamunqadr",
    ("اونجا", "ounjA"): "unjA", ("اونا", "ounA"): "unA",
    ("اومدم", "oumadam"): "umadam", ("اومدن", "oumadan"): "umadan",
    ("اومده", "oumade"): "umade", ("اومدنی", "oumadani"): "umadani",
    ("اونجایی", "ounjAyi"): "unjAyi", ("اون‌ها", "ounhA"): "unhA",
    ("آشپزخونه", "ASpazxAne"): "ASpazxune", ("سوشی", "sushi"): "suSi",
    ("چیکار", "Cikar"): "CikAr", ("توسعه", "toseyeeye"): "toseeye", ("گرمای", "garmAyeye"): "garmAye",
    ("قراره", "qarAreye"): "qarAre", ("قدم", "qaddame"): "qadame",
    ("بشه", "beshe"): "beSe", ("برام", "berAm"): "barAm",
    ("امروز", "Amruz"): "emruz", ("خیلی", "xeili"): "xeyli",
    ("اون", "oun"): "un", ("اومد", "oumad"): "umad",
    ("می‌شویم", "mishavim"): "miSavim", ("می‌شه", "mishe"): "miSe",
    ("خونه", "xAne"): "xune", ("خونه", "xAneye"): "xuneye",
    ("درباره", "darbAreyeye"): "darbAreye",
    # R5 Iranian Persian lexical & morphological repairs
    ("ششم", "SeSme"): "SeSome", ("ششم", "SeSm"): "SeSom",
    ("سرش", "sereS"): "sareS",
    ("سنتی", "sontiye"): "sonnatiye", ("سنتی", "sonti"): "sonnati",
    ("آفت‌ها", "AfthA"): "AfathA",
    ("صدام", "sadAm"): "sedAm",
    ("دسامبر", "desAmbore"): "desAmbre", ("دسامبر", "desAmbor"): "desAmbr",
    ("هی", "heyye"): "hey",
    ("وای", "vAye"): "vAy",
    ("انقدر", "angadr"): "enqad",
    ("انقدر", "anqadr"): "enqad",
    ("انقدر", "enqadr"): "enqad",
    # R9 colloquial & Iranian vowel repairs
    ("دنج", "danj"): "denj", ("دنج", "danje"): "denje",
    ("دویست", "devist"): "divist", ("دویست", "deviste"): "diviste",
    ("کل", "kole"): "kolle",
    # R6 Iranian Persian general lexical & morphological repairs
    ("آشنا", "AshenA"): "ASnA", ("آشنا", "ASenA"): "ASnA",
    ("بدون", "beduneye"): "bedune",
    ("کیلوهرتز", "kilohartze"): "kilohertze", ("کیلوهرتز", "kilohartz"): "kilohertz",
    ("کیلوهرتز", "kiluharetz"): "kilohertz", ("کیلوهرتز", "kiluharetze"): "kilohertze",
    ("کیلوهرتز", "kiluhartze"): "kilohertze", ("کیلوهرتز", "kiluhartz"): "kilohertz",
    ("هرتز", "hartz"): "hertz", ("هرتز", "hartze"): "hertze",
    ("به‌طور", "beture"): "betore", ("بطور", "beture"): "betore",
    ("می‌رسد", "mirasad"): "miresad",
    ("خوشحال", "xoSAl"): "xoShAl", ("خوشحالم", "xoSAlam"): "xoShAlam", ("خوشحالی", "xoSAli"): "xoShAli",
    ("محصولات", "mahasulAt"): "mahsulAt", ("محصولات", "mahasulAte"): "mahsulAte",
    ("فناوری", "fanavari"): "fanAvari", ("فناوری", "fanavariye"): "fanAvariye",
    ("مهلت", "mohellat"): "mohlat", ("مهلت", "mohellate"): "mohlate",
    ("ثبت‌نام", "sabtnAm"): "sabtenAm", ("ثبت‌نام", "sabtnAme"): "sabtenAme",
    ("تایید", "tayid"): "tAyid", ("تایید", "tayide"): "tAyide", ("تأیید", "tayid"): "tAyid",
    ("رستوران", "restorAn"): "resturAn", ("دانلود", "dAnlud"): "dAnlod",
    ("خودش", "xodaS"): "xodeS",
    ("همهی", "hamhi"): "hameye", ("همهی", "hamei"): "hameye",
    # R7 stress-audit lexical & morphological repairs
    ("تحت", "tahteye"): "tahte",
    ("فاین‌تیون", "fAyntion"): "fAyntiyun", ("فاینتیون", "fAyntion"): "fAyntiyun",
    ("هیئت‌مدیره", "heyatmodireye"): "heyate modireye",
    ("هیئت‌مدیره", "heyatmodire"): "heyate modire",
    ("هیات‌مدیره", "heyatmodireye"): "heyate modireye",
    ("هیات‌مدیره", "heyatmodire"): "heyate modire",
    ("رؤوس", "rouse"): "ro use", ("رؤوس", "rous"): "ro us",
    ("رئوس", "rouse"): "ro use", ("رئوس", "rous"): "ro us",
    ("گوشه‌ی", "gusheye"): "guSeye", ("گوشهٔ", "gusheye"): "guSeye",
    ("سنت", "cent"): "sent", ("سنت", "sont"): "sent",
    ("مگابیت", "megAbiyyat"): "megAbit", ("مگابیت", "megAbiyat"): "megAbit",
    ("گیگابیت", "gigAbiyyat"): "gigAbit", ("گیگابیت", "gigAbiyat"): "gigAbit",
    ("کیلوبیت", "kilobiyyat"): "kilobit", ("کیلوبیت", "kilobiyat"): "kilobit",
    ("گیگابایت", "gigabAyt"): "gigAbAyt", ("مگابایت", "megabAyt"): "megAbAyt",
    # R8 G2P-v4 authored diagnostic high-precision repairs
    ("کنار", "kenAreye"): "kenAre",
    ("پنجره", "panjare"): "panjere", ("پنجره", "panjareye"): "panjereye",
    ("سطح", "sateh"): "sath", ("سطح", "satehe"): "sathe",
    ("تغییر", "taqir"): "taqyir", ("تغییر", "taqire"): "taqyire",
    ("می‌رسیم", "mirasim"): "miresim",
    ("آقاهه", "AqAheye"): "AqAhe",
    ("سنت", "sennet"): "sonnat", ("سنت", "sennete"): "sonnate",
    ("درجه‌ی", "daraje"): "darajeye", ("درجهٔ", "daraje"): "darajeye",
}


_DAH_AFTER = {
    "دقیقه", "ثانیه", "ساعت", "درصد", "هزار", "میلیون", "میلیارد",
    "تومان", "ریال", "دلار", "یورو", "نفر", "روز", "ماه", "سال",
    "درجه", "درجه‌ی", "کیلومتر", "متر", "سانتی‌متر", "کیلو", "کیلوگرم", "گرم",
    "برابر", "تای", "تا", "عدد", "بار", "مرتبه", "صفحه", "فصل", "طبقه", "و",
}
_NOH_AFTER = _DAH_AFTER | {
    "پله", "ساله", "کلاس", "کتاب", "بخش", "قسمت", "مرحله", "امتیاز",
    "نمره", "مورد", "قطعه", "واحد", "شعبه", "جلد", "نوبت", "دور", "ممیز",
    "سنت", "پوند", "گیگابایت", "مگابایت", "ترابایت", "میلی‌ثانیه",
}
_PERSIAN_NUM_WORDS = frozenset({
    "صفر", "یک", "یه", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه",
    "ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده",
    "هجده", "نوزده", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد",
    "نود", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد",
    "نهصد", "هزار", "میلیون", "میلیارد", "تریلیون", "منفی", "ممیز", "چند", "نیم",
})
_HES_AFTER = {
    "می‌کنم", "میکنم", "می‌کنی", "میکنی", "می‌کنه", "میکنه",
    "می‌کنیم", "میکنیم", "می‌کنند", "میکنند", "کردم", "کردی", "کرد",
    "دارم", "داری", "داره", "خوبی", "بدی", "عجیبی", "قشنگی",
}
_DORE_AFTER = {
    "هم", "اتاق", "میز", "شهر", "خانه", "خونه", "ساختمان", "زمین", "میدان",
    "باغ", "پارک", "حیاط", "کمرش", "کمرم", "گردنش", "گردنم", "سرش", "سرم",
    "ماشین", "آتش", "آتیش", "درخت", "حوض", "استخر", "دریاچه", "دنیا", "جهان",
    "مسابقه", "اول", "دوم", "سوم", "چهارم", "پنجم", "نهایی", "بعدی", "موتور",
}
_DOR_AFTER = {
    "زد", "زدم", "زدیم", "زدند", "چرخید", "چرخیدم", "چرخاندم", "چرخاند",
    "چرخاندیم", "چرخاندند", "بچرخان", "بچرخانید", "بزن", "بزنیم", "رفت",
}
_ALAM_AFTER = {
    "عزاداری", "محرم", "تکیه", "هیات", "هیئت", "دسته", "حسین", "سیاه", "میدان",
}
_SIR_UNIT_BEFORE = {
    "یک", "یه", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده", "نیم", "چند", "حبه",
}
_YEKOM_MONTHS = {
    "فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
    "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند",
    "ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن",
    "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر", "ماه",
}
_YEKOM_BEFORE = {
    "رتبه", "رتبه‌ی", "رتبهٔ", "نفر", "جایگاه", "مقام", "ردیف", "سطر",
    "بند", "ماده", "ماده‌ی", "فصل", "بخش", "روز", "شب", "قرن", "هزاره",
    "هزاره‌ی", "سال", "طبقه", "طبقه‌ی", "درجه", "درجه‌ی", "نوع", "دسته",
    "دسته‌ی", "گروه", "پله", "پله‌ی", "مرحله", "مرحله‌ی", "قسمت", "جلد",
    "دفتر", "صفحه", "صفحه‌ی", "نوبت", "دور", "شماره", "شماره‌ی", "مسابقه",
}
_TU_LOC_AFTER = {
    "لحظه", "لحظه‌های", "خونه", "خانه", "اتاق", "شهر", "تهران", "ایران", "دنیا", "جهان",
    "زندگی", "جلسه", "کلاس", "مدرسه", "دانشگاه", "شرکت", "بازار", "پارک", "خیابون", "خیابان",
    "کوچه", "ماشین", "مترو", "قطار", "هواپیما", "کافه", "رستوران", "آشپزخونه", "آشپزخانه",
    "بیمارستان", "فرودگاه", "فروشگاه", "مغازه", "اداره", "دفتر", "حیاط", "باغ", "جنگل", "دریا",
    "آب", "هوا", "آسمون", "آسمان", "زمین", "دل", "دلم", "دلت", "دلش", "ذهن", "ذهنم", "ذهنت", "ذهنش",
    "سر", "سرم", "سرت", "سرش", "دست", "دستم", "دستت", "دستش", "جیب", "جیبم", "کیف", "کیفم",
    "کمد", "یخچال", "قابلمه", "لیوان", "فنجون", "بشقاب", "جعبه", "پاکت", "گوشی", "گوشیم",
    "سیستم", "برنامه", "اپ", "سایت", "اینترنت", "تلگرام", "اینستاگرام", "گوگل", "پروژه",
    "تیم", "کد", "فایل", "دیتا", "مدل", "مسیر", "راه", "طول", "عرض", "وسط", "میان", "قلب", "عمق",
    "شرایط", "موقعیت", "وضعیت", "حالت", "فضای", "فضا", "محیط", "زمینه", "حوزه", "سطح", "بخش",
    "قسمت", "دوره", "فصل", "پاییز", "زمستون", "زمستان", "تابستون", "تابستان", "بهار",
    "شب", "روز", "صبح", "عصر", "هفته", "ماه", "سال", "تاریخ", "جامعه", "فرهنگ", "مطب",
    "مراسم", "مهمونی", "سفر", "مسابقه", "بازی", "فیلم", "کتاب", "داستان", "پادکست", "آهنگ",
    "عکس", "ویدیو", "گروه", "کانال", "صفحه", "چت", "دلمون", "ذهنمون", "خونه‌مون", "شهرمون",
}
_TO_BEFORE_BLOCK = {"و", "با", "از", "به", "برای", "مال", "پیش", "کنار", "مثل", "شبیه", "عاشق", "بابت", "درباره", "درباره‌ی"}
_SECOND_SG_VERBS = {
    "هستی", "نیستی", "بودی", "نبودی", "شدی", "نشدی", "داری", "نداری", "کردی", "نکردی",
    "گفتی", "نگفتی", "رفتی", "نرفتی", "اومدی", "نیومدی", "آمدی", "نیامدی", "دیدی", "ندیدی",
    "خوردی", "نوشتی", "خوندی", "خواندی", "گذاشتی", "گرفتی", "دادی", "زدی", "بردی", "آوردی",
    "فهمیدی", "خواستی", "تونستی", "دانستی", "دونستی", "چطوری", "کجایی",
}


def _has_2sg_verb(words: list[str]) -> bool:
    for tok in words:
        if tok in _SECOND_SG_VERBS:
            return True
        if len(tok) >= 4 and tok.endswith("ی") and tok.startswith(("می‌", "نمی‌", "می", "نمی", "ب")):
            return True
    return False


def _has_any(word_set: set[str], cues: set[str]) -> bool:
    return bool(word_set & cues)


def contextual(words, i, phone):
    w = words[i]
    after = words[i+1] if i + 1 < len(words) else ""
    before = words[i-1] if i else ""
    wset = set(words)
    # Systematic double-Ezafe collapse: Negara occasionally emits trailing `-yeye`
    # on words ending in vowel + optional ی/ٔ (e.g. گرمایِ -> garmAyeye, درباره -> darbAreyeye).
    if phone.endswith("yeye") and len(phone) > 5 and w.rstrip("ِٔ").endswith(("ا", "ه", "و", "ی")):
        phone = phone[:-2]
    # Indefinite `-ه‌ای` ending (قورباغه‌ای -> qurbAqeyi, not collapsed qurbAqei)
    if w.endswith("ه‌ای") and phone.endswith("ei") and len(phone) > 3:
        phone = phone[:-2] + "eyi"
    # Temperature degree always takes Ezafe before scale (`درجه‌ی سانتی‌گراد`)
    if w in {"درجه", "درجه‌ی", "درجهٔ"} and after in {"سانتی‌گراد", "فارنهایت", "کلوین"}:
        return "darajeye"
    # IPv4 / version dot separator never takes Ezafe (`صد و نود و دو نقطه صد و شصت و هشت`)
    if w == "نقطه" and (before in _PERSIAN_NUM_WORDS or after in _PERSIAN_NUM_WORDS):
        return "noqte"
    # Negative sign before a numeric value never takes Ezafe (`منفی چهار ممیز پنج`)
    if w == "منفی" and after in _PERSIAN_NUM_WORDS:
        return "manfi"
    if (w == "اتاق" and before == "دمای" and after in {"منفی", "مثبت"}
            and i + 2 < len(words) and words[i + 2] in _PERSIAN_NUM_WORDS):
        return "otAq"
    if w.endswith("ِ") and w[:-1] in VOCALIZED:
        base = VOCALIZED[w[:-1]]
        return base + ("ye" if base[-1] in "eAiu" else "e")
    if w in VOCALIZED:
        base = VOCALIZED[w]
        if after and after not in {"را", "رو", "و", "به", "از", "در", "است", "بود"}:
            if phone.endswith("e") and not base.endswith("e"):
                return base + "e"
        return base
    if w == "ده" and phone == "deh" and (
        after in _DAH_AFTER or before in {"ساعت", "شماره", "عدد", "صفحه", "طبقه", "فصل", "و", "مساوی"}
    ):
        return "dah"
    if w == "حس" and phone == "has" and after in _HES_AFTER:
        return "hes"
    if w in {"دور", "دورِ"}:
        if after in _DORE_AFTER and phone in {"dure", "dur", "doreye"}:
            return "dore"
        if (before in _PERSIAN_NUM_WORDS or after in _DOR_AFTER) and phone in {"dur", "dure"}:
            return "dor"
        if w == "دورِ" and phone in {"doreye", "dure"}:
            return "dore"
    if w == "سیر":
        if (before in _SIR_UNIT_BEFORE or _has_any(wset, {
            "حبه", "غذا", "پیاز", "آشپزی", "ترشی", "طعم", "خورد", "خوردم", "خوردیم",
            "شکم", "شدم", "شدیم", "نشد", "نشدم", "گرسنه", "ناهار", "شام", "صبحانه", "سس", "ماست",
        })) and phone in {"seyr", "seyre"}:
            return "sire" if phone == "seyre" else "sir"
        if _has_any(wset, {
            "تاریخی", "تحول", "تکامل", "صعودی", "نزولی", "رویدادها", "حوادث", "داستان", "فرآیند", "فرایند", "تغییرات",
        }) and phone in {"sir", "sire"}:
            return "seyre" if phone == "sire" or after else "seyr"
    if w == "سنت":
        if before in _PERSIAN_NUM_WORDS or _has_any(wset, {"دلار", "یورو", "هزینه", "قیمت", "تخفیف", "پرداخت"}):
            return "sent"
        if phone in {"sent", "sennet", "sont", "sente", "sennete"}:
            return "sonnate" if phone.endswith("e") else "sonnat"
    if w == "ببر" and phone == "bebar":
        if before in {"یک", "یه", "دو", "سه", "چهار", "پنج", "این", "آن", "اون", "چند", "صدای", "عکس", "تصویر", "شکار"} or _has_any(wset, {
            "باغ", "وحش", "باغ‌وحش", "جنگل", "شیر", "پلنگ", "قفس", "حیوان", "حیوانات", "گربه‌سان",
        }):
            return "babr"
    if w == "مهر":
        has_ez = phone.endswith("e")
        if _has_any(wset, {
            "امضا", "تایید", "تأیید", "اداری", "رسمی", "برگه", "نامه", "سند", "کاغذ", "دفتر",
            "شرکت", "پاکت", "بدون", "بزن", "زد", "زدند", "خورد", "نماز", "تربت", "سجده",
            "اعتبار", "گذرنامه", "پاسپورت", "محضر", "ثبت", "دادگاه",
        }) and phone in {"mehr", "mehre"}:
            return "mohre" if has_ez else "mohr"
        if _has_any(wset, {"ماه", "پاییز", "فصل", "محبت", "عشق", "دوستی", "مهربانی", "آبان", "شهریور"}) and phone in {"mohr", "mohre"}:
            return "mehre" if has_ez else "mehr"
    if w == "پر":
        is_feather = before in {"یک", "یه", "دو", "سه", "چند"} or (
            after != "از" and _has_any(wset, {
                "بال", "کبوتر", "پرنده", "مرغ", "عقاب", "طاووس", "گنجشک", "کلاغ", "اردک", "غاز", "بالش", "قلم",
            })
        )
        if is_feather and phone in {"por", "pore"}:
            return "pare" if phone == "pore" else "par"
    if w == "کرم":
        if _has_any(wset, {"سیب", "میوه", "خاکی", "ابریشم", "آرد", "باغ", "خاک", "درخت", "برگ", "گیاه", "چوب", "سبزی", "حشره"}):
            return "kerme" if phone.endswith("e") else "kerm"
        if _has_any(wset, {"پوست", "دست", "صورت", "ضدآفتاب", "مرطوب‌کننده", "آرایشی", "داروخانه", "کیک", "شیرینی", "خامه", "کارامل", "وانیل"}):
            return "kereme" if phone.endswith("e") else "kerem"
        if _has_any(wset, {"بخشش", "جوانمردی", "لطف", "مروت", "سخاوت", "بزرگواری", "می‌شناختند"}):
            return "karame" if phone.endswith("e") else "karam"
    if w == "کره":
        if after in {"زمین", "شمالی", "جنوبی", "مریخ", "ماه"} or _has_any(wset, {
            "زمین", "شمالی", "جنوبی", "جغرافیا", "نقشه", "سیاره", "فضا", "توپ", "مدور", "هندسه", "شعاع", "قطر", "مریخ", "سئول",
        }):
            return "koreye" if phone.endswith("ye") or after in {"زمین", "شمالی", "جنوبی", "مریخ", "ماه"} else "kore"
        if after in {"بادام", "بادام‌زمینی", "حیوانی", "گیاهی", "محلی", "تازه"} or _has_any(wset, {
            "نان", "نون", "پنیر", "عسل", "مربا", "صبحانه", "صبحونه", "شیر", "ماست", "خامه", "روغن",
            "تفت", "ذوب", "کیک", "شیرینی", "سوپرمارکت", "لبنیات", "خرید", "خریدم", "خریده", "یخچال", "پخت", "خوشمزه",
        }):
            return "kareye" if phone.endswith("ye") or after in {"بادام", "بادام‌زمینی", "حیوانی", "گیاهی", "محلی", "تازه"} else "kare"
    if w == "کلیه":
        if _has_any(wset, {"پزشک", "دکتر", "بیمار", "بیمارستان", "سنگ", "درد", "پیوند", "دیالیز", "سالم", "عمل", "جراحی", "آزمایش", "بدن"}) or (i >= 2 and words[i-2:i] == ["هر", "دو"]):
            return "kolyeye" if phone.endswith("ye") and after not in {"سالم", "را", "رو", "ها", "است", "بود", "هستند"} else "kolye"
        if after.endswith(("ها", "‌ها")) or after in {"امور", "افراد", "اعضا", "اسناد", "مدارک", "خدمات", "موارد", "دانشجویان", "کاربران", "کارکنان", "شرکت‌کنندگان", "مراحل", "مسافران", "تجهیزات"}:
            return "kolliyeye"
    if w == "سر" and _has_any(wset, {"فاش", "اسرار", "راز", "مگو", "بماند", "بمونه", "پنهان", "مخفی", "محرمانه"}) and phone in {"sar", "sare"}:
        return "ser" if after in {"بین", "را", "رو", "است", "بود", "بماند", "بمونه", "فاش"} or not after else "serre"
    if w == "سم" and (after in {"اسب", "الاغ", "قاطر", "گاو", "آهو", "گوزن", "حیوان", "چهارپا"} or before == "صدای") and phone in {"sam", "same", "samme"}:
        return "somme" if after else "som"
    if w == "سحر":
        if _has_any(wset, {"جادو", "جادوگر", "طلسم", "افسون", "شعبده", "تبدیل", "خرافات"}) and phone in {"sahar", "sahare"}:
            return "sehre" if phone.endswith("e") else "sehr"
        if _has_any(wset, {"اذان", "بامداد", "رمضان", "سحری", "خروس", "سپیده", "طلوع", "بیدار", "صبح", "نماز"}) and phone in {"sehr", "sehre"}:
            return "sahare" if phone.endswith("e") else "sahar"
    if w == "دین":
        if _has_any(wset, {"پیروان", "اسلام", "مسیحیت", "یهود", "زرتشت", "مذهب", "اعتقاد", "باور", "ایمان", "خدا", "پیامبر", "مقدس", "الهی", "ادیان", "آیین"}) and phone in {"deyn", "deyne"}:
            return "din" if after in {"پیروان", "را", "رو", "است", "بود"} or not after else "dine"
        if _has_any(wset, {"ادا", "ادای", "پرداخت", "گردن", "بدهی", "قرض", "وطن", "بدهکار"}) and phone in {"din", "dine"}:
            return "deyne" if phone.endswith("e") else "deyn"
    if w == "ملک":
        if _has_any(wset, {"آسمان", "فرشته", "افسانه", "بهشت", "بال", "وحی", "جبرئیل"}) and phone in {"melk", "melke"}:
            return "malake" if phone.endswith("e") else "malak"
        if _has_any(wset, {"خانه", "زمین", "مسکن", "آپارتمان", "سند", "خرید", "فروش", "اجاره", "مشاور", "املاک", "تخلیه"}) and phone in {"malak", "malake", "malek", "maleke"}:
            return "melke" if phone.endswith("e") else "melk"
    if w == "عالم" and before in {"یک", "یه", "آن", "اون", "این", "چند"} and _has_any(wset, {"کتاب", "نوشت", "درس", "دانش", "شاگرد", "حوزه", "سخنرانی", "تألیف", "تالیف", "فقیه"}):
        return "Alem"
    if w == "حسن" and before in {"مهم‌ترین", "بزرگ‌ترین", "بهترین", "اصلی‌ترین", "تنها", "یک", "یه", "این", "چه", "دارای"} and after in {"این", "آن", "اون", "روش", "کار", "طرح", "برنامه", "سیستم", "مدل", "نیت", "خلق", "سابقه", "تفاهم", "شهرت"}:
        return "hosne"
    if w == "حکم" and _has_any(wset, {"اختلاف", "داور", "میانجی", "طرفین", "قضاوت", "انتخاب"}) and phone in {"hokm", "hokme"}:
        return "hakam"
    if w == "پست" and (before in {"چقدر", "خیلی", "بسیار", "آدم", "فرد", "انسان", "رفتار", "فطرت", "ذات"} or after in {"و", "فرومایه", "رذل"}) and not _has_any(wset, {
        "اداره", "نامه", "بسته", "کد", "پستی", "اینستاگرام", "تلگرام", "ارسال", "فرستاد", "منتشر", "گذاشت", "برق", "نگهبانی",
    }) and phone == "post":
        return "past"
    if w == "مردم" and not after and _has_any(wset, {"خنده", "گرسنگی", "ترس", "گرما", "سرما", "خستگی", "عصبانیت", "تعجب", "شدت"}) and phone == "mardom":
        return "mordam"
    if w == "کشت":
        if _has_any(wset, {"گندم", "برنج", "زعفران", "کشاورزی", "محصول", "مزرعه", "پاییزه", "بهاره", "دیم", "آبی", "گلخانه", "دانه", "بذر", "برداشت"}) and phone in {"koSt", "koSte"}:
            return "keSte" if phone.endswith("e") else "keSt"
        if _has_any(wset, {"قاتل", "مقتول", "تفنگ", "چاقو", "دشمن", "شکارچی", "مار", "پشه", "حشره"}) and phone in {"keSt", "keSte"}:
            return "koSt"
    if w == "شکر":
        if _has_any(wset, {"خدا", "خداوند", "خدایا", "نعمت", "سلامتی", "سپاس", "حمد", "گزار", "بجا", "به‌جا"}) and phone in {"Sekar", "Sekare"}:
            return "Sokre" if phone.endswith("e") else "Sokr"
        if _has_any(wset, {"چای", "شیرینی", "کیک", "قهوه", "قاشق", "گرم", "کیلو", "نمک", "آرد", "روغن", "شیرین", "تلخ", "حل", "بریز"}) and phone in {"Sokr", "Sokre"}:
            return "Sekare" if phone.endswith("e") else "Sekar"
    if w == "خرد":
        if _has_any(wset, {"دانش", "عقل", "اندیشه", "فلسفه", "حکمت", "بشر", "انسانی", "جمعی", "فردوسی", "شاهنامه"}) and phone in {"xord", "xorde"}:
            return "xerade" if phone.endswith("e") else "xerad"
        if _has_any(wset, {"پیاز", "گوجه", "سبزی", "سیر", "سیب‌زمینی", "گوشت", "شیشه", "سنگ", "پول", "سکه", "ریز"}) and phone in {"xerad", "xerade"}:
            return "xorde" if phone.endswith("e") else "xord"
    if w == "داداش" and i == 0 and phone == "dAdASe" and after == "من":
        after2 = words[i + 2] if i + 2 < len(words) else ""
        if after2 in {"بهت", "که", "خودم", "دارم", "می‌گم", "میگم", "برات", "تورو", "واقعاً", "اصلاً"}:
            return "dAdAS"
    if w == "دی" and phone == "di" and (
        after in {"ماه", "هزار"} or before.endswith(("م", "اول"))
    ):
        return "dey"
    if w == "دکمه" and phone == "dokme" and after and after not in {"را", "رو", "و", "به", "از", "در", "است", "بود"}:
        return "dokmeye"
    if w == "بهت" and phone == "boht":
        if after in {"نشون", "سود", "گفتم", "می‌گم", "میگم", "زنگ", "قول", "بگم", "کمک", "بدم", "بده", "دادم", "خبر"}:
            return "behet"
    if w == "روش" and phone == "raveS" and after == "کار":
        return "ruS"
    if w.endswith("‌ها") and phone.endswith("hAhA"):
        return phone[:-2]
    if w == "بیان" and before in {"می‌تونن", "میتونن", "باید", "نمی‌تونن"} and after not in {"کنن", "کنند", "کردن", "کنیم", "کنه"}:
        return "biyAn"
    if w == "صفر" and after == "ممیز":
        return "sefr"
    if w == "نه" and before in {"شماره", "عدد", "صفحه", "ساعت", "طبقه", "فصل"} and phone == "na":
        return "noh"
    if w == "نه" and after in _NOH_AFTER and phone == "na":
        return "noh"
    if w == "علم" and ((i >= 2 and words[i-2:i] == ["پرچم", "و"]) or after in _ALAM_AFTER or (_has_any(wset, {"مراسم", "عزاداری", "محرم", "عاشورا", "تاسوعا", "تکیه", "حسینیه"}) and _has_any(wset, {"بلند", "برداشتند", "کردند"}))):
        return "alame" if after in _ALAM_AFTER else "alam"
    if w == "گل" and words[i+1:i+3] == ["و", "لای"]:
        return "gel"
    if w == "گل" and after in {"رز", "لاله", "سرخ", "نرگس", "یاس"}:
        return "gole"
    if w == "کی":
        if phone == "ki" and after in {
            "میاد", "می‌آد", "میای", "می‌آی", "بیای", "بیاد", "میره", "می‌ره", "می‌رسی", "میرسی",
            "شروع", "تموم", "تمام", "برمی‌گردی", "برمیگردی", "برگشتی", "آماده", "باز", "بسته",
        }:
            return "key"
        if phone == "key" and before in {"گفتی", "می‌دونی", "میدونی", "دیدی", "فهمیدی", "نمی‌دونم", "نمیدونم"} and after in {
            "پشت", "توی", "تو", "اونجا", "اینجا", "زنگ", "در", "درب", "خونه", "اتاق", "بود", "هست",
            "اومد", "آمد", "رفت", "گفت", "کرد", "زد", "نوشت",
        }:
            return "ki"
    if w == "مرد" and not after and (
        before in {"دیروز", "ناگهان", "دیشب", "پارسال", "تنگ"}
        or _has_any(wset, {"ماهی", "تنگ", "آکواریوم", "بیماری", "تصادف", "گرسنگی", "تشنگی", "سکته", "آخرین"})
    ):
        return "mord"
    if w == "یکم" and phone in {"yekom", "yekome", "yekam"}:
        is_ordinal = (
            after in _YEKOM_MONTHS
            or after == "تا"
            or before in _YEKOM_BEFORE
            or _has_any(wset, {"رتبه", "رتبه‌ی", "نفر", "جایگاه", "مقام", "قرن", "فروردین", "اردیبهشت", "خرداد", "شهریور", "آبان", "آذر", "بهمن", "اسفند"})
        )
        return "yekom" if is_ordinal else "yekam"
    if w == "تو" and phone in {"to", "tu"} and after:
        if before in _TO_BEFORE_BLOCK:
            return "to"
        if after in _TU_LOC_AFTER or after.endswith(("های", "‌های")):
            return "tu"
        if after in {"این", "اون", "آن", "همین", "همون", "یه", "یک", "هر"}:
            return "to" if _has_2sg_verb(words[i + 1 :]) else "tu"
    return VERBS.get(w, REPAIRS.get((w, phone), phone))


def finish_clause(words, phones):
    """Fix localized errors after splitting without requiring global alignment."""
    tokens = phones.split()
    if not words or not tokens:
        return phones
    # For clauses with contractions, use exact surface + phoneme evidence.
    # Preserve the number of occurrences (including repeated interjections).
    local = {
        "کرمان": ("keremAn", "kermAn"),
        "آقایی": ("AghAyi", "AqAyi"), "اومده": ("oumade", "umade"),
        "می‌خوایم": ("mikhAyam", "mixAym"), "می‌خواهد": ("mikhAhad", "mixAhad"),
    }
    if "هفده" in words:
        tokens = ["hefdah" if p in {"haftde", "haftdah"} else p for p in tokens]
    for word, (bad, good) in local.items():
        if word in words and tokens.count(bad) == words.count(word):
            tokens = [good if p == bad else p for p in tokens]
    if "خب" in words and tokens.count("xob") == words.count("خب") and len(tokens) > len(words):
        for i in range(len(tokens)-1):
            if tokens[i:i+2] == ["xob", "xab"] and "خواب" not in words:
                tokens.pop(i+1)
                break
    # Only change a terminal verb when its generated form is a known variant.
    if words[-1] in {"می‌خوایم", "میخوایم"} and tokens[-1] in {"mikhAyam", "mixAyim", "mixAyam"}:
        tokens[-1] = "mixAym"
    if words[-1] == "داره" and tokens[-1] == "dArah":
        tokens[-1] = "dAre"
    # Require evidence in both strings. "نه" can also mean "no".
    if "نه" in words and "na" in tokens:
        tens = {"بیست": "bist", "سی": "si", "چهل": "Cehel", "پنجاه": "panjAh",
                "شصت": "Sast", "هفتاد": "haftAd", "هشتاد": "haStAd", "نود": "navad",
                "صد": "sad", "هزار": "hezAr"}
        for i in range(2, len(words)):
            if words[i-1:i+1] == ["و", "نه"] and words[i-2] in tens:
                for j in range(2, len(tokens)):
                    if (tokens[j-2] == tens[words[i-2]] and tokens[j-1] in {"o", "va"}
                            and tokens[j] == "na"):
                        tokens[j] = "noh"
                        break
    if "جی دی پی" in " ".join(words):
        for i in range(len(tokens)-1):
            if tokens[i:i+2] == ["jiday", "pi"]:
                tokens[i:i+2] = ["ji", "di", "pi"]
                break
    # Collapse colloquial `...ه‌ست` contractions split by Negara into `<base> set`
    # (e.g. فوق‌العاده‌ست -> "foqolAde set" -> "foqolAdest").
    if any(w.endswith("ه‌ست") for w in words) and "set" in tokens and len(tokens) > len(words):
        collapsed: list[str] = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i + 1] == "set" and tokens[i].endswith("e"):
                collapsed.append(tokens[i] + "st")
                i += 2
            else:
                collapsed.append(tokens[i])
                i += 1
        if len(collapsed) >= len(words):
            tokens = collapsed
    return " ".join(tokens)
