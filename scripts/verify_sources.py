from collect import *
import hashlib,csv
records=list(csv.DictReader((D/'metadata.csv').open(encoding='utf-8-sig')))
pages=api(pageids='|'.join(r['id'] for r in records),prop='imageinfo',iiprop='url|size|sha1|extmetadata',iiurlwidth=1280)['pages']
(C/'commons_metadata.json').write_text(json.dumps(pages,ensure_ascii=False,indent=1),'utf8')
for r in records:
    meta=pages[r['id']]['imageinfo'][0]
    def field(key):
        return html.unescape(re.sub('<[^>]*>','',meta['extmetadata'][key]['value'])).strip()
    assert field('LicenseShortName')==r['license']
    assert field('LicenseUrl')==r['license_url']
    assert field('Artist')==r['author']
    assert r['url']==meta['url'] and r['page']==meta['descriptionurl']
    assert json.loads(r['dimensions'])==[meta['width'],meta['height']]
    assert r['download_url'] in (meta['url'],meta.get('thumburl'))
    if r['download_url']==meta['url']:
        assert hashlib.sha1((D/'raw'/r['raw_file']).read_bytes()).hexdigest()==meta['sha1']
print(len(records),'sources vérifiées')
