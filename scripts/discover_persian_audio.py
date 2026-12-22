"""Collect metadata only. Every result is quarantined. No audio or training writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse, quote
from xml.etree import ElementTree as ET
import json, re, time, requests

OUT = Path("outputs/discovery")
HOSTS = set("anchor.fm media.rss.com feeds.acast.com rss.castbox.fm feed.podbean.com feeds.redcircle.com www.omnycontent.com feed.dotcast.org feeds.megaphone.fm feeds.buzzsprout.com feeds.simplecast.com feeds.soundcloud.com".split())
QUERIES = ['کتاب صوتی','داستان کوتاه','پادکست فارسی']

def get(url):
    for _ in range(4):
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.netloc not in HOSTS | {'www.aparat.com','itunes.apple.com'}:
            raise ValueError('host outside scope')
        with requests.get(url, timeout=12, stream=True, allow_redirects=False) as r:
            if r.is_redirect:
                url = r.headers['Location']
                continue
            r.raise_for_status()
            data = bytearray()
            for chunk in r.iter_content(65536):
                data.extend(chunk)
                if len(data)>12000000:
                    raise ValueError('oversize')
            return bytes(data)
    raise ValueError('redirect limit')

def seconds(s):
    if not re.fullmatch(r'\d+(?::[0-5]?\d){0,2}(?:\.\d+)?',s.strip()):
        return None
    n = 0
    for v in s.split(':'):
        n = 60*n + float(v)
    return n if 0<n<86400 else None

def rights(node):
    return [str((e.text or '').strip() or e.get('url',''))[:300] for e in node if e.tag.split('}')[-1].lower() in ('license','copyright','rights')]

def rss(pair):
    url,name = pair
    raw = get(url)
    if b'<!ENTITY' in raw.upper() or b'\0' in raw:
        raise ValueError('unsafe xml')
    channel = ET.fromstring(raw).find('channel')
    for item in channel.findall('item'):
        yield dict(source='RSS',publisher=name,url=url,title=item.findtext('title'),language=channel.findtext('language'),
                   key=item.findtext('guid') or item.findtext('link') or item.findtext('title'),
                   seconds=seconds(item.findtext('{*}duration') or ''),rights=rights(channel)+rights(item))

def aparat(pair):
    uid,query = pair
    time.sleep(.55)
    url = 'https://www.aparat.com/api/v0/videos/'+uid
    x = json.loads(get(url))['data']
    if x['uid']!=uid:
        raise ValueError('uid mismatch')
    d=x.get('description') or ''
    yield dict(source='Aparat',publisher=x.get('owner_username'),url='https://www.aparat.com/v/'+uid,title=x['title'],query=query,
               key=uid,seconds=int(x.get('duration') or 0),rights=[x[k] for k in ('license','license_name','copyright','rights') if x.get(k)],
               hints=re.findall(r'.{0,40}(?:creative commons|creativecommons.org|کریتیو کامنز|CC[- ]BY|CC0|مجوز انتشار).{0,80}',d,re.I))

def collect(fn,pairs,workers):
    def run(pair):
        try:
            return list(fn(pair))
        except Exception as e:
            print(fn.__name__,pair[0],type(e).__name__,flush=True)
            return []
    with ThreadPoolExecutor(workers) as pool, (OUT/(fn.__name__+'.jsonl')).open('w') as f:
        for rows in pool.map(run,pairs.items()):
            for row in rows:
                print(json.dumps(row,ensure_ascii=False), file=f)
            f.flush()

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if any((OUT/name).exists() for name in ('rss.jsonl','aparat.jsonl')):
        raise SystemExit('Archive the previous discovery snapshot before collecting again.')
    feeds,videos={},{}
    for q in QUERIES:
        for kind,url in [('rss','https://itunes.apple.com/search?term='+quote(q)+'&media=podcast&limit=50'),('ap','https://www.aparat.com/etc/api/videoBySearch/text/'+quote(q))]:
            try:
                data=json.loads(get(url))
                if kind=='rss':
                    for x in data['results']:
                        if x.get('feedUrl'):
                            feeds.setdefault(x['feedUrl'],x['collectionName'])
                else:
                    for x in data['videobysearch']:
                        if re.fullmatch('[a-zA-Z0-9]+',x['uid']):
                            videos.setdefault(x['uid'],q)
            except Exception as e:
                print(kind,q,type(e).__name__,flush=True)
    print(len(feeds),len(videos),flush=True)
    with ThreadPoolExecutor(2) as executor:
        job=executor.submit(collect,rss,feeds,5)
        collect(aparat,videos,2)
        job.result()
