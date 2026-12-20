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
    ("انقدر", "angadr"): "enqadr",
    ("انقدر", "anqadr"): "enqadr",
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
}


_DAH_AFTER = {
    "دقیقه", "ثانیه", "ساعت", "درصد", "هزار", "میلیون", "میلیارد",
    "تومان", "ریال", "دلار", "یورو", "نفر", "روز", "ماه", "سال",
    "درجه", "کیلومتر", "متر", "سانتی‌متر", "کیلو", "کیلوگرم", "گرم",
    "برابر", "تای", "تا", "عدد", "بار", "مرتبه", "صفحه", "فصل", "طبقه", "و",
}
_HES_AFTER = {
    "می‌کنم", "میکنم", "می‌کنی", "میکنی", "می‌کنه", "میکنه",
    "می‌کنیم", "میکنیم", "می‌کنند", "میکنند", "کردم", "کردی", "کرد",
    "دارم", "داری", "داره", "خوبی", "بدی", "عجیبی", "قشنگی",
}
_DORE_AFTER = {
    "هم", "اتاق", "میز", "شهر", "خانه", "خونه", "ساختمان", "زمین", "میدان",
    "باغ", "پارک", "حیاط", "کمرش", "کمرم", "گردنش", "گردنم", "سرش", "سرم",
    "ماشین", "آتش", "آتیش", "درخت", "حوض", "استخر", "دریاچه", "دنیا", "جهان",
}
_ALAM_AFTER = {
    "عزاداری", "محرم", "تکیه", "هیات", "هیئت", "دسته", "حسین", "سیاه", "میدان",
}
_SIR_UNIT_BEFORE = {
    "یک", "یه", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده", "نیم", "چند",
}


def contextual(words, i, phone):
    w = words[i]
    after = words[i+1] if i + 1 < len(words) else ""
    before = words[i-1] if i else ""
    # Systematic double-Ezafe collapse: Negara occasionally emits trailing `-yeye`
    # on words ending in vowel + optional ی/ٔ (e.g. گرمایِ -> garmAyeye, درباره -> darbAreyeye).
    if phone.endswith("yeye") and len(phone) > 5 and w.rstrip("ِٔ").endswith(("ا", "ه", "و", "ی")):
        phone = phone[:-2]
    # Indefinite `-ه‌ای` ending (قورباغه‌ای -> qurbAqeyi, not collapsed qurbAqei)
    if w.endswith("ه‌ای") and phone.endswith("ei") and len(phone) > 3:
        phone = phone[:-2] + "eyi"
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
        if w == "دورِ" and phone in {"doreye", "dure"}:
            return "dore"
    if w == "سیر" and before in _SIR_UNIT_BEFORE and phone in {"seyr", "seyre"}:
        return "sire" if phone == "seyre" else "sir"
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
    if w == "نه" and after in {"درصد", "هزار", "میلیون", "میلیارد", "ممیز", "تومان", "ریال"}:
        return "noh"
    if w == "علم" and ((i >= 2 and words[i-2:i] == ["پرچم", "و"]) or after in _ALAM_AFTER):
        return "alame" if after in _ALAM_AFTER else "alam"
    if w == "کره" and after in {"زمین", "شمالی", "جنوبی", "مریخ", "ماه"}:
        return "koreye"
    if w == "کره" and after in {"بادام", "بادام‌زمینی", "حیوانی", "گیاهی", "محلی", "تازه"}:
        return "kareye"
    if w == "گل" and words[i+1:i+3] == ["و", "لای"]:
        return "gel"
    if w == "گل" and after in {"رز", "لاله", "سرخ", "نرگس", "یاس"}:
        return "gole"
    if w == "کی" and phone == "ki" and after in {
        "میاد", "می‌آد", "میای", "می‌آی", "بیای", "بیاد", "میره", "می‌ره", "می‌رسی", "میرسی",
        "شروع", "تموم", "تمام", "برمی‌گردی", "برمیگردی", "برگشتی", "آماده", "باز", "بسته",
    }:
        return "key"
    if w == "مرد" and before in {"دیروز", "ناگهان", "دیشب"} and not after:
        return "mord"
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
