"""Prose discovery shortlist. Never authorizes training or media acquisition."""
import csv
import json
import re
from pathlib import Path
from collections import defaultdict

ROOT = Path('outputs/discovery')
CC = "Creative Commons Attribution license (reuse allowed)"
# Manually selected prose titles from the first search. Exclude poetry, scripture,
# non-Persian listings, unattributed compilations and known Nava archive IDs.
BOOKS = set("""jambX23kyOQ lcI1mSyHmTE CHFgKIpiOh8 d7GbR_fwfQM EVdhedlCEns
E1A1gmxSEAs aH-c7N3Lj68 A2_dsvV-OVk 35Lte__U8pA 3eJegwPqHww YXXZ66wqzTI
544I-T0rHZI 9DkqESEc8PY PiUWsyDmUIc HUrlcZfc9Og NzgE50LoxSE zSP-OXhfj_4
JUS-ZMFp9AA 1SA3Lz59a14 vnuy7-Jt8XI VONp-3Vxs5w""".split())
PODCASTS = set("""6Ux0_BPYIkg XB4E92t2HTs fRqhMCDDdR0 t-Hy3S4XHa8
4XCqFRDjtlk 2PhBPUtc_xc SjqGp_psQOI clmydze-GyY""".split())
STORIES = set("""ihQsSr0Glxs Jc0knCgGm70 WOThGx35dR4 V38-GTI8m4w h47y09_0c1c
g8StrESxghA ZLRYbjsEO7c Um7T1_TU8ew oKNOvDj0kzo RtrDgWoLmGA 7mjFWyyvtDc
Bj3gVkvZCZo cXsaY1bw0ng FyuD1eTd8fQ gB2N_AVlSxk M7XZrUJlfEw 5_XpzOQ0VPY
A-QuWKr7AsI l7mbsU7bA1I eYe2RaMVWSw Oo2_TowdA20""".split())
EXCLUDE = re.compile('شاهنامه|شاه نامه|حافظ خوانی|خیام|گنجور|مولانا|شعر|سعدی|فردوسی|مثنوی|غزل|بوستان|گلستان|شاعران|ganjoor|poetry|shahnameh|ferdowsi',re.I)

def read(name):
    with (ROOT / (name+'.jsonl')).open() as f:
        yield from map(json.loads,f)

def export(name,rows):
    if not rows:
        raise ValueError('empty inventory')
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v) for k,v in row.items()})

def main():
    archive=Path('../stt-nimruz/crawler/nava-audio-crawler/data/yt-data')
    cached={p.name.split('.')[0] for p in archive.glob('*.info.json')}
    if not cached:
        raise ValueError('Nava archive index unavailable')
    yt={r['id']:r for r in read('verified')}
    print('checked',len(yt),'local ID overlap',sorted(cached & yt.keys()))
    rows=[]
    for group,ids in [('book',BOOKS),('story',STORIES),('podcast',PODCASTS)]:
        for uid in sorted(ids-cached):
            r=yt.get(uid,{})
            if r.get('license')!=CC or not r.get('duration'):
                print('unverified',uid)
                continue
            hints=re.findall(r'.{0,18}(?:موسیقی|هوش مصنوعی|music|CC BY-NC|CC BY-SA|all rights reserved|صدای مصنوعی).{0,36}',r.get('description',''),re.I)
            rows.append(dict(group=group,channel=r['channel'],title=r['title'],url=r['webpage_url'],
                             seconds=r['duration'],license=r['license'],description_flags=' | '.join(hints),
                             status='HOLD - check authorship, translation, voice, music, access, duplication and sound'))
        subset=[x for x in rows if x['group']==group]
        print(group,len(subset),sum(x['seconds'] for x in subset)/3600)
    export('youtube_leads',rows)
    feeds=defaultdict(list)
    for r in read('rss'):
        if r['language']=='fa' and not EXCLUDE.search(r['publisher']+' '+(r['title'] or '')):
            feeds[r['url']].append(r)
    summary=[dict(feed=g[0]['publisher'],url=url,episodes=len(g),missing_duration=sum(not x['seconds'] for x in g),
                  hours=round(sum(x['seconds'] or 0 for x in g)/3600,3),status='HOLD - no rights verified',
                  rights=' | '.join(sorted({str(i) for x in g for i in x['rights']}))[:500]) for url,g in feeds.items()]
    print('rss',len(feeds),sum(x['episodes'] for x in summary),sum(x['hours'] for x in summary))
    export('podcast_feeds',sorted(summary,key=lambda x:-x['hours']))
    ap=[dict(title=x['title'],url=x['url'],seconds=int(x['seconds']),publisher=x['publisher'],rights=x['rights'],hints=x['hints'],status='HOLD') for x in read('aparat') if x['query'] in ('کتاب صوتی','پادکست فارسی','داستان کوتاه') and not EXCLUDE.search(x['title']) and not re.search('قرآن|سوره|آنونس|آموزش ساخت پادکست',x['title'])]
    print('aparat',len(ap),sum(x['seconds'] for x in ap)/3600)
    export('aparat_leads',ap)

if __name__=='__main__':
    main()
