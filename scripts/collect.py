import requests,json,re,html,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
D=Path('data')
C=D/'review'
C.mkdir(exist_ok=True)
def get(url,**params):
    for i in range(3):
        r=requests.get(url,params=params,headers={'User-Agent':'ZelligeAI/0.2 (EMSI academic dataset; Python requests)'},timeout=50)
        if r.status_code!=429:break
        time.sleep(int(r.headers.get('Retry-After',600)))
    r.raise_for_status()
    return r
def api(**kw):
    return get('https://commons.wikimedia.org/w/api.php',action='query',format='json',**kw).json()['query']
def gather(cat):
    f=C/'sources.json'
    rows=json.loads(f.read_text('utf8')) if f.exists() else []
    ids=[str(x['pageid']) for x in api(list='categorymembers',cmtitle='Category:'+cat,cmlimit=500)['categorymembers'] if x['title'].lower().endswith(('.jpg','.jpeg','.png')) and x['pageid'] not in {a['id'] for a in rows}]
    for k in range(0,len(ids),50):
        for x in api(pageids='|'.join(ids[k:k+50]),prop='imageinfo',iiprop='url|size|extmetadata',iiurlwidth=250)['pages'].values():
            a=x['imageinfo'][0]
            e=a['extmetadata']
            def val(key):return html.unescape(re.sub('<[^>]*>','',e.get(key,{}).get('value',''))).strip()
            lic=val('LicenseShortName')
            u=val('LicenseUrl')
            author=val('Artist')
            if min(a['width'],a['height'])<512 or not author or not re.fullmatch(r'CC (BY(-SA)? [1-4]\.0|0)',lic) or not re.match('https?://creativecommons.org/(licenses/by(-sa)?/|publicdomain/zero/)',u):continue
            rows.append(dict(id=x['pageid'],title=x['title'],author=author,license=lic,license_url=u,url=a['url'],page=a['descriptionurl'],thumb=a['thumburl'],category=cat,credit=val('Attribution')))
        f.write_text(json.dumps(rows,ensure_ascii=False,indent=1),'utf8')
    print(len(rows),flush=True)
    def thumb(i):
        p=C/f'{i}.jpg'
        if p.exists():return
        try:
            im=Image.open(BytesIO(get(rows[i]['thumb']).content))
            im.convert('RGB').save(p)
        except Exception as ex: print(i,str(ex)[:25],flush=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(thumb,range(len(rows))))
if __name__=='__main__':gather(sys.argv[1])
