from collect import *
path=C/'openverse.json'
found={}
for q in ['zellige','zellij','Morocco mosaic','moroccan tiles','Fez tiles','Marrakech tiles']:
    for pg in range(1,4):
        r=requests.get('https://api.openverse.org/v1/images/',params=dict(q=q,license='by,cc0,by-sa',source='flickr',page_size=20,page=pg),timeout=30)
        if not r.ok:print(r.status_code);break
        for a in r.json()['results']:
            if a['creator'] and a['license_url'] and a['license'] in ['by','cc0','by-sa'] and 'zellig ' not in (a['title'] or '').lower():
                found[a['id']]=a
        path.write_text(json.dumps(list(found.values()),ensure_ascii=False),'utf8')
        time.sleep(2)
        if pg>=r.json()['page_count']:break
print(len(found))
