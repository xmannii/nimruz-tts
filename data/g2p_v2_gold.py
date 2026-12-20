"""Handcrafted, linguist-verified Iranian Persian gold dataset & held-out benchmark for Nimruz G2P-v2.

Strict invariants verified by `validate_gold_sets()`:
1. Every phoneme string uses ONLY Negara v7.1's exact 28-symbol ASCII alphabet
   (`aAeiou bptsjChxdzrZSqfkglmnvy` — zero OOV characters like `w`, `c`, `E`, `O`, `U`, `I`).
2. Every `(surface, phoneme)` pair has exact word-count parity with `aligned_words(surface)`.
3. Zero overlap between `GOLD_TRAIN_PAIRS` and `GOLD_EVAL_PAIRS` (honest held-out evaluation).
"""

from __future__ import annotations

from typing import List, Tuple

from nimruz_tts.g2p_negara import aligned_words

VALID_NEGARA_CHARS = frozenset("aAeiou bptsjChxdzrZSqfkglmnvy")

# (category, surface, phoneme)
GOLD_TRAIN_PAIRS: List[Tuple[str, str, str]] = [
    # --- 1. Homographs in real Iranian Persian contexts ---
    ("homograph", "فکر کنم ده دقیقه دیر برسم", "fekr konam dah daqiqe dir beresam"),
    ("homograph", "فردا ساعت ده و نیم صبح جلسه داریم", "fardA sAate dah o nim sobh jalase dArim"),
    ("homograph", "ده درصد تخفیف برای کاربران جدید", "dah darsad taxfif barAye kArbarAne jadid"),
    ("homograph", "فقط ده روز تا پایان پروژه باقی مانده", "faqat dah ruz tA pAyAne proje bAqi mAnde"),
    ("homograph", "او ده هزار تومان برای قهوه پرداخت کرد", "u dah hezAr tumAn barAye qahve pardAxt kard"),
    ("homograph", "این ده کوچک در دامنه کوه قرار دارد", "in deh kuCak dar dAmaneye kuh qarAr dArad"),
    ("homograph", "مردم آن ده به کشاورزی مشغول هستند", "mardome An deh be keSAvarzi maSqul hastand"),
    ("homograph", "تابستان گذشته به یک ده سرسبز در شمال رفتیم", "tAbestAne gozaSte be yek deh sarsabz dar SomAl raftim"),
    ("homograph", "حس می‌کنم واقعاً شبیه خودمه", "hes mikonam vAqean Sabihe xodame"),
    ("homograph", "حس خوبی نسبت به این تصمیم دارم", "hesse xubi nesbat be in tasmim dAram"),
    ("homograph", "حس کردم هوا یهو خیلی سرد شد", "hes kardam havA yeho xeyli sard Sod"),
    ("homograph", "یه حس عجیبی بهم می‌گه موفق می‌شیم", "ye hesse ajibi behem mige movaffaq miSim"),
    ("homograph", "دور میدان شلوغ بود", "dore meydAn Soluq bud"),
    ("homograph", "بیایید دوباره دور هم جمع بشیم", "biyAyid dobAre dore ham jam beSim"),
    ("homograph", "دور میز آشپزخونه نشستیم و چای خوردیم", "dore mize ASpazxune neSastim o CAy xordim"),
    ("homograph", "زمین به دور خورشید می‌چرخد", "zamin be dore xorSid miCarxad"),
    ("homograph", "خانه ما از مرکز شهر خیلی دور نیست", "xAneye mA az markaze Sahr xeyli dur nist"),
    ("homograph", "ایستگاه مترو از اینجا خیلی دور است", "istgAhe metro az injA xeyli dur ast"),
    ("homograph", "آن روستا در منطقه‌ای دور افتاده بود", "An rustA dar mantaqei dur oftAde bud"),
    ("homograph", "کره زمین بسیار زیبا است", "koreye zamin besyAr zibA ast"),
    ("homograph", "تیم کره جنوبی عالی بازی کرد", "time koreye jonubi Ali bAzi kard"),
    ("homograph", "کره را روی نان تازه بمال", "kare rA ruye nAne tAze bemAl"),
    ("homograph", "کره محلی و عسل برای صبحانه گرفتیم", "kareye mahalli va asal barAye sobhAne gereftim"),
    ("homograph", "کره بادام‌زمینی خیلی مقوی است", "kareye bAdAmzamini xeyli moqavvi ast"),
    ("homograph", "گل سرخ باغچه در بهار شکوفه داد", "gole sorxe bAqCe dar bahAr Sekufe dAd"),
    ("homograph", "گل نرگس بوی فوق‌العاده‌ای دارد", "gole narges buye foqolAdei dArad"),
    ("homograph", "کفش‌هایم پر از گل و لای شد", "kafShAyam por az gel o lAy Sod"),
    ("homograph", "کوزه‌گر با گل نرم ظرف می‌سازد", "kuzegar bA gele narm zarf misAzad"),
    ("homograph", "روی برگ یک کرم کوچک بود", "ruye barg yek kerme kuCak bud"),
    ("homograph", "کرم ضدآفتاب را فراموش نکن", "kereme zeddeAftAb rA farAmuS nakon"),
    ("homograph", "کرم و بخشش او زبانزد همه بود", "karam va baxSeSe u zabAnzade hame bud"),
    ("homograph", "علم و فناوری سرعت پیشرفت را دو برابر کرد", "elm va fanAvari sorate piSraft rA do barAbar kard"),
    ("homograph", "پرچم و علم را در میدان برافراشتند", "parCam va alam rA dar meydAn barAfrAStand"),
    ("homograph", "آن مرد مسن بسیار مهربان بود", "An marde mosen besyAr mehrabAn bud"),
    ("homograph", "درخت قدیمی باغچه بر اثر خشکسالی مرد", "deraxte qadimiye bAqCe bar asare xoSksAli mord"),
    ("homograph", "کمی شکر در چای بریز", "kami Sekar dar CAy beriz"),
    ("homograph", "خدا را شکر همه‌چیز به خوبی پیش رفت", "xodA rA Sokr hameCiz be xubi piS raft"),
    ("homograph", "عدد صفر ممیز دو بسیار کوچک است", "adade sefr momayyez do besyAr kuCak ast"),
    ("homograph", "فردا صبح به سفر شمال می‌رویم", "fardA sobh be safare SomAl miravim"),
    ("homograph", "فقط نه درصد از بودجه باقی مانده", "faqat noh darsad az budje bAqi mAnde"),
    ("homograph", "ساعت نه شب با هم تماس می‌گیریم", "sAate noh Sab bA ham tamAs migirim"),
    ("homograph", "نه من اصلاً همچین چیزی نگفتم", "na man aslan hamCin Cizi nagoftam"),
    ("homograph", "دارم بهت می‌گم عجله نکن", "dAram behet migam ajale nakon"),
    ("homograph", "بعداً حتماً بهت زنگ می‌زنم", "badan hatman behet zang mizanam"),
    ("homograph", "همه از شنیدن این خبر در بهت فرو رفتند", "hame az Senidane in xabar dar boht foru raftand"),
    ("homograph", "شاید سرش خیلی شلوغ بوده", "SAyad sareS xeyli Soluq bude"),
    ("homograph", "سر ساعت هشت در دفتر حاضر باش", "sare sAate haSt dar daftar hAzer bAS"),
    ("homograph", "این یک سر محرمانه میان ما دو نفر است", "in yek serre mahramAne miyAne mA do nafar ast"),
    ("homograph", "لیوان تا لبه پر از آب سرد است", "livAn tA labe por az Abe sard ast"),
    ("homograph", "یک پر سفید روی زمین افتاده بود", "yek pare sefid ruye zamin oftAde bud"),
    ("homograph", "مهر و محبت خانواده بهترین سرمایه است", "mehr va mohabbate xAnevAde behtarin sarmAye ast"),
    ("homograph", "در ماه مهر مدارس باز می‌شوند", "dar mAhe mehr madAres bAz miSavand"),
    ("homograph", "مدیر شرکت نامه را با مهر رسمی تأیید کرد", "modire Serkat nAme rA bA mohre rasmi tayid kard"),
    ("homograph", "این ملک در مرکز تهران ارزش بالایی دارد", "in melk dar markaze tehrAn arzeSe bAlAyi dArad"),
    ("homograph", "پست الکترونیک خود را بررسی کنید", "poste elektronik xod rA barresi konid"),
    ("homograph", "او از رفتار پست آن فرد بسیار ناراحت شد", "u az raftAre paste An fard besyAr nArAhat Sod"),
    ("homograph", "تیم ما بازی دیشب را با اختلاف برد", "time mA bAziye diSab rA bA extelAf bord"),
    ("homograph", "شیر تازه را روی میز گذاشتم", "Sire tAze rA ruye miz gozAStam"),
    ("homograph", "شیر آب آشپزخانه را محکم بستم", "Sire Abe ASpazxAne rA mohkam bastam"),
    ("homograph", "در این شهر ترک عادت آسان نیست", "dar in Sahr tarke Adat AsAn nist"),
    ("homograph", "روی دیوار یک ترک عمیق افتاده بود", "ruye divAr yek tarake amiq oftAde bud"),

    # --- 2. Spoken Tehran colloquial Persian & contractions ---
    ("colloquial", "سلام خوبی خیلی وقته خبری ازت نبود", "salAm xubi xeyli vaqte xabari azat nabud"),
    ("colloquial", "چیکار می‌کنی این روزا همه چیز روبه‌راهه", "CikAr mikoni in ruzA hame Ciz ruberAhe"),
    ("colloquial", "من رفتم خونه که کلیدها رو بردارم", "man raftam xune ke kelidhA ro bardAram"),
    ("colloquial", "کلیدها رو روی میز آشپزخونه جا گذاشتم", "kelidhA ro ruye mize ASpazxune jA gozAStam"),
    ("colloquial", "بیا بریم یه قهوه داغ بخوریم", "biyA berim ye qahveye dAq bexorim"),
    ("colloquial", "راستش اولش مطمئن نبودم اینقدر خوب دربیاد", "rAsteS avvalaS motmaen nabudam inqadr xub darbiyAd"),
    ("colloquial", "ولی الان که فکرشو می‌کنم ایده خیلی خوبیه", "vali alAn ke fekreSo mikonam ideye xeyli xubiye"),
    ("colloquial", "شام چی بخوریم امشب بریم بیرون یا سفارش بدیم", "SAm Ci bexorim emSab berim birun yA sefAreS bedim"),
    ("colloquial", "آره بابا دیروز بهش زنگ زدم ولی جواب نداد", "Are bAbA diruz beheS zang zadam vali javAb nadAd"),
    ("colloquial", "ببخشید می‌شه یه بار دیگه آدرس رو برام بفرستی", "bebaxSid miSe ye bAre dige Adres ro barAm beferesti"),
    ("colloquial", "چقدر قهوه اینجا خوشمزه‌ست حتماً دوباره میایم", "Ceqadr qahve injA xoSmazest hatman dobAre miyAym"),
    ("colloquial", "فوق‌العاده‌ست این بهترین نتیجه‌ای بود که گرفتیم", "foqolAdest in behtarin natijei bud ke gereftim"),
    ("colloquial", "هوای امروز واقعاً عالیه‌ست بیا بریم پیاده‌روی", "havAye emruz vAqean Aliyest biyA berim piyAderavi"),
    ("colloquial", "این آهنگ چقدر قشنگه‌ست اسمش چیه", "in Ahang Ceqadr qaSangest esmeS Ciye"),
    ("colloquial", "دیشب تا دیر وقت بیدار مونده بودم", "diSab tA dir vaqt bidAr munde budam"),
    ("colloquial", "امروز صبح که نتیجه رو دیدم واقعاً خستگیم در رفت", "emruz sobh ke natije ro didam vAqean xastegim dar raft"),
    ("colloquial", "خبر عالی دارم بالاخره تونستیم نسخه جدید رو بسازیم", "xabare Ali dAram belaxare tunestim nosxeye jadid ro besAzim"),
    ("colloquial", "باورم نمی‌شه بالاخره همه‌مون دوباره دور هم جمع شدیم", "bAvaram nemiSe belaxare hamamun dobAre dore ham jam Sodim"),
    ("colloquial", "خیالت راحت باشه تا فردا ظهر همه‌چیز رو آماده می‌کنم", "xiyAlat rAhat bASe tA fardA zohr hameCiz ro AmAde mikonam"),
    ("colloquial", "یه لحظه گوشی دستت باشه الان میام پایین", "ye lahze guSi dastet bASe alAn miyAm pAyin"),
    ("colloquial", "یه ثانیه صبر کن الان یادم اومد", "ye sAniye sabr kon alAn yAdam umad"),
    ("colloquial", "خب راستش نمی‌دونم چی بگم بذار یه کم فکر کنم", "xob rAsteS nemidunam Ci begam bezAr ye kam fekr konam"),
    ("colloquial", "می‌خوایم درباره یه موضوع خیلی جذاب صحبت کنیم", "mixAym darbAreye ye mozue xeyli jazzAb sohbat konim"),
    ("colloquial", "اونا هم قراره آخر هفته بیان شمال", "unA ham qarAre Axare hafte biyAn SomAl"),
    ("colloquial", "اونجا خیلی شلوغ بود ولی خیلی خوش گذشت", "unjA xeyli Soluq bud vali xeyli xoS gozaSt"),
    ("colloquial", "همون چیزی که منتظرش بودیم بالاخره آماده شد", "hamun Cizi ke montazereS budim belaxare AmAde Sod"),
    ("colloquial", "وای سریع بیا ببین چی شده", "vAy sari biyA bebin Ci Sode"),
    ("colloquial", "هی صدام رو می‌شنوی سریع بیا اینجا", "hey sedAm ro miSenavi sari biyA injA"),
    ("colloquial", "اِ صبر کن ببینم تو واقعاً اون خونه رو اجاره کردی", "e sabr kon bebinam to vAqean un xune ro ejAre kardi"),
    ("colloquial", "دمت گرم واقعا کارمون رو راه انداختی", "damet garm vAqean kAremun ro rAh andAxti"),
    ("colloquial", "مرسی بابت کمکت خیلی لطف کردی", "mersi bAbate komaket xeyli lotf kardi"),
    ("colloquial", "چطوری رفیق اوضاع چطور پیش می‌ره", "Cetori rafiq ozA Cetor piS mire"),
    ("colloquial", "نمی‌تونم الان جواب بدم بعداً باهات تماس می‌گیرم", "nemitunam alAn javAb bedam badan bAhAt tamAs migiram"),
    ("colloquial", "می‌دونم سخته ولی از پسش برمیایم", "midunam saxte vali az paseS barmiyAym"),
    ("colloquial", "بگو ببینم دقیقاً کجا گیر کردی", "begu bebinam daqiqan kojA gir kardi"),
    ("colloquial", "اینم از نسخه جدید که قولشو داده بودم", "inam az nosxeye jadid ke qoleSo dAde budam"),
    ("colloquial", "ازش پرسیدم ولی هنوز جوابی نداده", "azaS porsidam vali hanuz javAbi nadAde"),
    ("colloquial", "باهاش صحبت کردم قراره فردا بیاد شرکت", "bAhAS sohbat kardam qarAre fardA biyAd Serkat"),
    ("colloquial", "واقعاً از ته دل برات خوشحالم", "vAqean az tahe del barAt xoShAlam"),
    ("colloquial", "تو واقعاً زحمت کشیدی حق تو بود این موفقیت", "to vAqean zahmat keSidi haqqe to bud in movaffaqiyyat"),
    ("colloquial", "اگه از این راه بریم شاید نیم ساعت زودتر برسیم", "age az in rAh berim SAyad nim sAat zudtar beresim"),
    ("colloquial", "بذار ببینم اگه این دو تا بخش رو جابه‌جا کنیم بهتر می‌شه", "bezAr bebinam age in do tA baxS ro jAbejA konim behtar miSe"),
    ("colloquial", "ترافیک تهران امروز واقعاً وحشتناکه", "terAfike tehrAn emruz vAqean vahSatnAke"),
    ("colloquial", "هوای آخر هفته قراره آفتابی باشه", "havAye Axare hafte qarAre AftAbi bASe"),
    ("colloquial", "اگه پایه‌ای بریم بیرون یه چرخی بزنیم", "age pAyei berim birun ye Carxi bezanim"),

    # --- 3. Ordinals (یکم..سی‌ام), dates, clocks, decimals, currency ---
    ("numbers", "روز یکم فروردین آغاز سال نو است", "ruze yekome farvardin AqAze sAle no ast"),
    ("numbers", "قدم اول فایل رو باز کن و قدم دوم روی دکمه ذخیره بزن", "qadame avval fAyl ro bAz kon va qadame dovvom ruye dokmeye zaxire bezan"),
    ("numbers", "نفر اول و نفر دوم و نفر سوم جایزه گرفتند", "nafare avval va nafare dovvom va nafare sevvom jAyeze gereftand"),
    ("numbers", "طبقه چهارم و طبقه پنجم در حال بازسازی است", "tabaqeye CahArom va tabaqeye panjom dar hAle bAzsAzi ast"),
    ("numbers", "تاریخ بیست و ششم آذر هزار و چهارصد و پنج", "tArixe bist o SeSome Azar hezAr o CahArsad o panj"),
    ("numbers", "در روز ششم مسابقه نتیجه نهایی مشخص شد", "dar ruze SeSome mosAbeqe natijeye nahAyi moSaxxas Sod"),
    ("numbers", "فصل هفتم و فصل هشتم این کتاب بسیار خواندنی است", "fasle haftom va fasle haStom in ketAb besyAr xAndani ast"),
    ("numbers", "در قرن نهم و دهم علم در ایران شکوفا شد", "dar qarne nohom va dahom elm dar irAn SekufA Sod"),
    ("numbers", "یازدهم بهمن و دوازدهم اسفند جلسه داریم", "yAzdahome bahman va davAzdahome esfand jalase dArim"),
    ("numbers", "سیزدهم فروردین روز طبیعت است", "sizdahome farvardin ruze tabiat ast"),
    ("numbers", "چهاردهم تیر و پانزدهم مرداد هوا خیلی گرم است", "CahArdahome tir va pAnzdahome mordAd havA xeyli garm ast"),
    ("numbers", "شانزدهم دسامبر دو هزار و بیست و شش", "SAnzdahome desAmbre do hezAr o bist o SeS"),
    ("numbers", "هفدهم شهریور و هجدهم آبان تاریخ تحویل پروژه است", "hefdahome Sahrivar va hejdahome AbAn tArixe tahvile proje ast"),
    ("numbers", "نوزدهم دی و بیستم اردیبهشت گزارش منتشر شد", "nuzdahome dey va bistome ordibeheSt gozAreS montaSer Sod"),
    ("numbers", "بیست و یکم خرداد تا سی‌ام خرداد نمایشگاه باز است", "bist o yekome xordAd tA siyome xordAd namAyeSgAh bAz ast"),
    ("numbers", "در ماه ژانویه و فوریه برف سنگینی بارید", "dar mAhe ZAnviye va fevriye barfe sangini bArid"),
    ("numbers", "ماه سپتامبر و اکتبر و نوامبر فصل پاییز است", "mAhe septAmbr va oktobr va novAmbr fasle pAyiz ast"),
    ("numbers", "جلسه ساعت پانزده و نیم در طبقه چهار برگزار می‌شود", "jalase sAate pAnzdah o nim dar tabaqeye CahAr bargozAr miSavad"),
    ("numbers", "قطار ساعت هفت و چهل و پنج دقیقه حرکت می‌کند", "qatAr sAate haft o Cehel o panj daqiqe harekat mikonad"),
    ("numbers", "تا ساعت سیزده و بیست دقیقه به ایستگاه مشهد می‌رسد", "tA sAate sizdah o bist daqiqe be istgAhe maShad miresad"),
    ("numbers", "نسخه دو ممیز پنج سی و هفت درصد سریع‌تر کار می‌کند", "nosxeye do momayyez panj si o haft darsad saritar kAr mikonad"),
    ("numbers", "در صفر ممیز دو ثانیه اولین بخش صدا پخش می‌شود", "dar sefr momayyez do sAniye avvalin baxSe sedA paxS miSavad"),
    ("numbers", "مبلغ کل فاکتور یک میلیون و هشتصد و پنجاه هزار تومان شد", "mablaqe kolle fAktor yek milyun o haStsad o panjAh hezAr tumAn Sod"),
    ("numbers", "با بودجه پانصد میلیون ریال قرارداد جدید امضا شد", "bA budjeye pAnsad milyun riyAl qarArdAde jadid emzA Sod"),
    ("numbers", "دمای هوا امشب به منفی چهار درجه می‌رسد", "damAye havA emSab be manfiye CahAr daraje miresad"),
    ("numbers", "سرعت باد بیست و هشت کیلومتر بر ساعت است", "sorate bAd bist o haSt kilometr bar sAat ast"),
    ("numbers", "از میان صد و بیست و پنج شرکت‌کننده سه نفر برگزیده شدند", "az miyAne sad o bist o panj Serkatkonande se nafar bargozide Sodand"),
    ("numbers", "تا ساعت چهارده نسخه جدید را برای صد و پنجاه کاربر تست می‌کنیم", "tA sAate CahArdah nosxeye jadid rA barAye sad o panjAh kArbar test mikonim"),
    ("numbers", "شماره نه و شماره ده هر دو آماده هستند", "SomAreye noh va SomAreye dah har do AmAde hastand"),
    ("numbers", "دو هزار و نه سال بسیار مهمی بود", "do hezAr o noh sAle besyAr mohemmi bud"),

    # --- 4. Ezafe chains, formal news & zero double-Ezafe ---
    ("formal", "پژوهشگران دانشگاه تهران موفق به طراحی سامانه هوشمندی شدند", "paZuheSgarAne dAneSgAhe tehrAn movaffaq be tarrAhiye sAmAneye huSmandi Sodand"),
    ("formal", "پژوهشگاه ژئوفیزیک کشور گزارش زلزله دیشب را منتشر کرد", "paZuheSgAhe Zeofizike keSvar gozAreSe zelzeleye diSab rA montaSer kard"),
    ("formal", "توسعه زیرساخت‌های دیجیتال بهره‌وری کسب‌وکارهای کوچک را افزایش می‌دهد", "toseeye zirsAxthAye dijitAl bahrevariye kasbokArhAye kuCak rA afzAyeS midahad"),
    ("formal", "معماری سنتی ایران با اقلیم کویری سازگار شده است", "memAriye sonnatiye irAn bA eqlime kaviri sAzgAr Sode ast"),
    ("formal", "موسیقی سنتی ایرانی در سراسر جهان طرفداران زیادی دارد", "musiqiye sonnatiye irAni dar sarAsare jahAn tarafdArAne ziyAdi dArad"),
    ("formal", "اعضای هیئت مدیره بر ضرورت شفافیت مالی تأکید کردند", "azAye heyate modire bar zarurate SaffAfiyyate mAli takid kardand"),
    ("formal", "کتابخانه ملی ایران یکی از بزرگ‌ترین گنجینه‌های نسخه‌های خطی است", "ketAbxAneye melliye irAn yeki az bozorgtarin ganjinehAye nosxehAye xatti ast"),
    ("formal", "کشاورز زمین را برای کشت پاییزی آماده کرد و آفت‌ها را از بین برد", "keSAvarz zamin rA barAye keSte pAyizi AmAde kard va AfathA rA az beyn bord"),
    ("formal", "گل سرخ باغچه در گرمای تابستان نیاز به آبیاری منظم دارد", "gole sorxe bAqCe dar garmAye tAbestAn niyAz be AbyAriye monazzam dArad"),
    ("formal", "در خانه قدیمی مادربزرگ بوی چای تازه پیچیده بود", "dar xAneye qadimiye mAdarbozorg buye CAye tAze piCide bud"),
    ("formal", "کتاب شعر حافظ را از قفسه چوبی اتاق مطالعه برداشتم", "ketAbe Sere hAfez rA az qafaseye Cubiye otAqe motAlee bardAStam"),
    ("formal", "پنجره بزرگ گالری نقاشی رو به باغ سرسبز چنارها باز می‌شد", "panjareye bozorge gAleriye naqqASi ru be bAqe sarsabze CenArhA bAz miSod"),
    ("formal", "این یک سؤال مهم درباره آینده فناوری است", "in yek soAle mohem darbAreye Ayandeye fanAvari ast"),
    ("formal", "در گزارش جدید سازمان هواشناسی کاهش دما پیش‌بینی شده است", "dar gozAreSe jadide sAzmAne havASenAsi kAheSe damA piSbini Sode ast"),
    ("formal", "برای حفظ سلامت روان خواب کافی نقشی تعیین‌کننده دارد", "barAye hefze salAmate ravAn xAbe kAfi naqSi tayinkonande dArad"),
    ("formal", "این نشست علمی با حضور استادان و دانشجویان برگزار شد", "in neSaste elmi bA hozure ostAdAn va dAneSjuyAn bargozAr Sod"),
    ("formal", "موضوع جذاب امروز هوش مصنوعی و پردازش گفتار فارسی است", "mozue jazzAbe emruz huSe masnui va pardAzeSe goftAre fArsi ast"),
    ("formal", "لطفاً به این نکته با دقت کامل توجه کنید", "lotfan be in nokte bA deqqate kAmel tavajjoh konid"),
    ("formal", "وضعیت کاملاً جدی است و باید تصمیم قطعی بگیریم", "vaziyyat kAmelan jeddi ast va bAyad tasmime qati begirim"),
    ("formal", "این یک نمونه گفتار عادی با لحن طبیعی و آرام است", "in yek nemuneye goftAre Adi bA lahne tabii va ArAm ast"),
    ("formal", "برای ارزیابی کیفیت صدا از معیارهای دقیق استفاده می‌کنیم", "barAye arzyAbiye keyfiyyate sedA az meyarhAye daqiq estefAde mikonim"),
    ("formal", "دولت جدید برنامه حمایت از استارتاپ‌ها را اعلام کرد", "dolate jadid barnAmeye hemAyat az estArtAphA rA elAm kard"),
    ("formal", "عید نوروز در فرهنگ ایرانی جایگاه ویژه‌ای دارد", "eyde noruz dar farhange irAni jAygAhe viZei dArad"),
    ("formal", "این مسئله نیاز به بررسی دقیق‌تر و کارشناسی دارد", "in masale niyAz be barresiye daqiqtar va kArSenAsi dArad"),
    ("formal", "سرمایه انسانی مهم‌ترین دارایی هر شرکت فناوری است", "sarmAyeye ensAni mohemtarin dArAyiye har Serkate fanAvari ast"),
    ("formal", "تولید محتوای صوتی با کیفیت استودیویی ساده شده است", "tolide mohtavAye soti bA keyfiyyate estodiyoyi sAde Sode ast"),

    # --- 5. Silent-v (خو), tech vocabulary, brands & daily Persian ---
    ("vocab", "خواندن کتاب‌های خوب ذهن را باز می‌کند", "xAndane ketAbhAye xub zehn rA bAz mikonad"),
    ("vocab", "خواهر من دانشجوی مهندسی نرم‌افزار است", "xAhare man dAneSjuye mohandesiye narmafzAr ast"),
    ("vocab", "دیشب خواب خیلی عمیقی داشتم", "diSab xAbe xeyli amiqi dAStam"),
    ("vocab", "از شنیدن این خبر خیلی خوشحال شدم", "az Senidane in xabar xeyli xoShAl Sodam"),
    ("vocab", "خودم به تنهایی همه تنظیمات را انجام دادم", "xodam be tanhAyi hameye tanzimAt rA anjAm dAdam"),
    ("vocab", "این غذا واقعاً خوشمزه و عالی است", "in qazA vAqean xoSmaze va Ali ast"),
    ("vocab", "مدل پشمک یک روی مک‌بوک خیلی سریع اجرا می‌شود", "modele paSmak yek ruye makbuk xeyli sari ejrA miSavad"),
    ("vocab", "تیم هوش مصنوعی نیمروز مدل نوا و پشمک را ساخته است", "time huSe masnuiye nimruz modele navA va paSmak rA sAxte ast"),
    ("vocab", "مدل کارامل دو برای تبدیل متن به گفتار طراحی شده است", "modele kArAmel do barAye tabdile matn be goftAr tarrAhi Sode ast"),
    ("vocab", "اپلیکیشن جدید روی آیفون و اندروید منتشر شد", "aplikeySene jadid ruye Ayfon va androyd montaSer Sod"),
    ("vocab", "پادکست امروز را در یوتیوب و تلگرام منتشر کردیم", "pAdkaste emruz rA dar yutyub va telegrAm montaSer kardim"),
    ("vocab", "لینک فایل صوتی را از طریق واتساپ و ایمیل فرستادم", "linke fAyle soti rA az tariqe vAtsap va imeyl ferestAdam"),
    ("vocab", "در صفحه اینستاگرام نیمروز نمونه صداها را بشنوید", "dar safheye instAgrAme nimruz nemune sedAhA rA beSnavid"),
    ("vocab", "سرور اصلی با کارت گرافیک جدید بسیار پایدار است", "servere asli bA kArte gerAfike jadid besyAr pAydAr ast"),
    ("vocab", "دیتاست صوتی فارسی با دقت بالا پاکسازی شد", "deytAsete sotiye fArsi bA deqqate bAlA pAksAzi Sod"),
    ("vocab", "پشتیبانی آنلاین ما بیست و چهار ساعته فعال است", "poStibAniye AnlAyne mA bist o CahAr sAate faAl ast"),
    ("vocab", "به‌روزرسانی جدید سرعت پاسخگویی را دو برابر کرده است", "beruzresAniye jadid sorate pAsoxguyi rA do barAbar karde ast"),
    ("vocab", "لطفاً رمز عبور خود را در جای امن نگهداری کنید", "lotfan ramze obure xod rA dar jAye amn negahdAri konid"),
    ("vocab", "دکمه ذخیره را بزنید تا تغییرات ثبت شوند", "dokmeye zaxire rA bezanid tA taqyirAt sabt Savand"),
    ("vocab", "دکمه شروع را فشار دهید و چند ثانیه منتظر بمانید", "dokmeye Sorue rA feSAr dahid va Cand sAniye montazer bemAnid"),
    ("vocab", "کیفیت صدا در نسخه جدید واقعاً چشمگیر است", "keyfiyyate sedA dar nosxeye jadid vAqean CeSmgir ast"),
    ("vocab", "صدام الان واضح و شفاف می‌رسه", "sedAm alAn vAzeh va SaffAf mirese"),
    ("vocab", "لپ‌تاپ جدیدم برای کدنویسی و آموزش مدل عالیه", "laptApe jadidam barAye kodnevisi va AmuzeSe model Aliye"),
    ("vocab", "اسنپ گرفتم تا زودتر به جلسه برسم", "esnap gereftam tA zudtar be jalase beresam"),
    ("vocab", "سفارش دیجی‌کالا امروز صبح به دستم رسید", "sefAreSe dijikAlA emruz sobh be dastam resid"),
]

# STRICTLY HELD-OUT HARD IRANIAN PERSIAN BENCHMARK (NEVER USED IN TRAINING!)
GOLD_EVAL_PAIRS: List[Tuple[str, str, str]] = [
    # Homographs (unseen sentences)
    ("homograph", "تنها ده دقیقه تا شروع سخنرانی باقی مانده است", "tanhA dah daqiqe tA Sorue soxanrAni bAqi mAnde ast"),
    ("homograph", "مادربزرگم در یک ده آرام زندگی می‌کرد", "mAdarbozorgam dar yek deh ArAm zendegi mikard"),
    ("homograph", "دور حیاط قدیمی درختان چنار بلند بودند", "dore hayAte qadimi deraxtAne CenAre boland budand"),
    ("homograph", "دانشگاه از خانه جدید ما خیلی دور است", "dAneSgAh az xAneye jadide mA xeyli dur ast"),
    ("homograph", "حس می‌کنم این نسخه از قبلی خیلی بهتره", "hes mikonam in nosxe az qabli xeyli behtare"),
    ("homograph", "کره شمالی و کره جنوبی در شرق آسیا هستند", "koreye SomAli va koreye jonubi dar Sarqe AsiyA hastand"),
    ("homograph", "کمی کره تازه روی برنج داغ گذاشتم", "kami kareye tAze ruye berenje dAq gozAStam"),
    ("homograph", "گل لاله در بهار بسیار زیبا می‌شود", "gole lAle dar bahAr besyAr zibA miSavad"),
    ("homograph", "بعد از باران جاده پر از گل شده بود", "bad az bArAn jAdde por az gel Sode bud"),
    ("homograph", "نه درصد کاربران نسخه جدید را نصب کردند", "noh darsade kArbarAn nosxeye jadid rA nasb kardand"),
    ("homograph", "نه من هنوز فرصت نکردم ببینمش", "na man hanuz forsat nakardam bebinameS"),
    ("homograph", "شکر خدا اوضاع کاریمون خیلی بهتر شده", "Sokre xodA ozAe kArimun xeyli behtar Sode"),
    ("homograph", "چای بدون شکر برای سلامتی بهتر است", "CAye bedune Sekar barAye salAmati behtar ast"),
    ("homograph", "فردا بهت خبر می‌دم کی بیای", "fardA behet xabar midam key biyAy"),
    ("homograph", "شاید سرش توی کار خودش گرم بوده", "SAyad sareS tuye kAre xodeS garm bude"),

    # Spoken Tehran colloquial & contractions (unseen)
    ("colloquial", "این مدل واقعاً فوق‌العاده‌ست و خیلی طبیعی حرف می‌زنه", "in model vAqean foqolAdest va xeyli tabii harf mizane"),
    ("colloquial", "غذای این رستوران خیلی خوشمزه‌ست حتماً امتحان کن", "qazAye in resturAn xeyli xoSmazest hatman emtehAn kon"),
    ("colloquial", "می‌خوایم امشب بریم خونه دوستمون", "mixAym emSab berim xuneye dustemun"),
    ("colloquial", "هی صدام رو داری یا قطع شد", "hey sedAm ro dAri yA qat Sod"),
    ("colloquial", "وای باورم نمی‌شه انقدر سریع تموم شد", "vAy bAvaram nemiSe enqadr sari tamum Sod"),
    ("colloquial", "خب بذار یه کم بیشتر روش کار کنیم", "xob bezAr ye kam biStar ruS kAr konim"),
    ("colloquial", "اگه می‌تونی یه بار دیگه برام بفرستش", "age mituni ye bAre dige barAm beferesteS"),
    ("colloquial", "امروز خیلی خوشحال شدم که بالاخره دیدمت", "emruz xeyli xoShAl Sodam ke belaxare didamet"),
    ("colloquial", "راستش نمی‌دونم چرا اینقدر شلوغ شده", "rAsteS nemidunam CerA inqadr Soluq Sode"),
    ("colloquial", "یه لحظه وایسا الان از آشپزخونه میام", "ye lahze vAysA alAn az ASpazxune miyAm"),

    # Ordinals, dates & numbers (unseen)
    ("numbers", "روز ششم فروردین به سفر رفتیم", "ruze SeSome farvardin be safar raftim"),
    ("numbers", "جلسه چهارم و پنجم هفته آینده برگزار می‌شود", "jalaseye CahArom va panjom hafteye Ayande bargozAr miSavad"),
    ("numbers", "هفدهم آذر آخرین مهلت ثبت‌نام است", "hefdahome Azar Axarin mohlate sabtenAm ast"),
    ("numbers", "بیستم دسامبر گزارش سالانه منتشر خواهد شد", "bistome desAmbr gozAreSe sAlAne montaSer xAhad Sod"),
    ("numbers", "ساعت ده و بیست دقیقه قطار به ایستگاه رسید", "sAate dah o bist daqiqe qatAr be istgAh resid"),
    ("numbers", "ضریب خطا به صفر ممیز هشت درصد کاهش یافت", "zaribe xatA be sefr momayyez haSt darsad kAheS yAft"),
    ("numbers", "طبقه نهم ساختمان منظره بسیار زیبایی دارد", "tabaqeye nohome sAxtemAn manzareye besyAr zibAyi dArad"),
    ("numbers", "شرکت‌کننده دوازدهم رکورد جدیدی ثبت کرد", "Serkatkonandeye davAzdahom rekorde jadidi sabt kard"),

    # Ezafe, formal & modern Persian (unseen)
    ("formal", "در گرمای تابستان مصرف برق افزایش می‌یابد", "dar garmAye tAbestAn masrafe barq afzAyeS miyAbad"),
    ("formal", "درباره این سؤال مهم باید بیشتر تحقیق کنیم", "darbAreye in soAle mohem bAyad biStar tahqiq konim"),
    ("formal", "فرش دستباف بخشی از هنر سنتی ایران است", "farSe dastbAf baxSi az honare sonnatiye irAn ast"),
    ("formal", "آفت‌ها به محصولات کشاورزی خسارت زدند", "AfathA be mahsulAte keSAvarzi xesArat zadand"),
    ("formal", "روی دکمه تایید کلیک کنید تا فایل دانلود شود", "ruye dokmeye tAyid kelik konid tA fAyl dAnlod Savad"),
    ("formal", "رئیس هیئت مدیره گزارش مالی را ارائه داد", "raise heyate modire gozAreSe mAli rA erAe dAd"),
    ("formal", "موضوع اصلی نشست امروز توسعه فناوری بود", "mozue asliye neSaste emruz toseeye fanAvari bud"),
    ("formal", "مدل پشمک روی مک‌بوک با کیفیت عالی اجرا می‌شود", "modele paSmak ruye makbuk bA keyfiyyate Ali ejrA miSavad"),
    ("formal", "خواندن روزنامه صبحگاهی عادت همیشگی او بود", "xAndane ruznAmeye sobhgAhi Adate hamiSegiye u bud"),
    ("formal", "بهره‌وری تیم فنی در ماه گذشته رشد چشمگیری داشت", "bahrevariye time fanni dar mAhe gozaSte roSde CeSmgiri dASt"),
]


def validate_gold_sets() -> None:
    """Assert strict Negara alphabet validity, word-count parity, and zero train/eval leakage."""
    train_surfaces = set()
    for split, pairs in (("train", GOLD_TRAIN_PAIRS), ("eval", GOLD_EVAL_PAIRS)):
        for cat, surf, ph in pairs:
            bad_chars = set(ph) - VALID_NEGARA_CHARS
            if bad_chars:
                raise ValueError(f"[{split}/{cat}] Invalid Negara chars {bad_chars} in '{ph}' for '{surf}'")
            nw = len(aligned_words(surf))
            np_ = len(ph.split())
            if nw != np_:
                raise ValueError(f"[{split}/{cat}] Word mismatch ({nw} vs {np_}): '{surf}' -> '{ph}'")
            if split == "train":
                train_surfaces.add(surf)
            elif surf in train_surfaces:
                raise ValueError(f"Leakage between train and eval: '{surf}'")


if __name__ == "__main__":
    validate_gold_sets()
    print(f"GOLD_TRAIN_PAIRS={len(GOLD_TRAIN_PAIRS)}, GOLD_EVAL_PAIRS={len(GOLD_EVAL_PAIRS)} — ALL VALID!")
