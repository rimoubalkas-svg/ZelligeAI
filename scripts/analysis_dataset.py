from dataset import *
rows=list(csv.DictReader((D/'metadata.csv').open(encoding='utf-8-sig')))
def chart(title,counts,filename):
    im=Image.new('RGB',(860,120+60*len(counts)),'#f3f8fa')
    draw=ImageDraw.Draw(im)
    def label(x,y,text,size=21):
        draw.text((x,y),text,font=ImageFont.truetype('arial.ttf',size),fill='#082c4b')
    label(30,25,title,28)
    for i,(key,value) in enumerate(counts.items()):
        y=92+60*i
        label(30,y,key)
        x=248+int(value/max(counts.values())*515)
        draw.rectangle((248,y,x,y+26),fill=['#087e83','#bf8937','#24587c'][i%3])
        label(x+12,y,str(value))
    im.save(D/filename)
licenses=Counter(r['license'] for r in rows)
chart('Licences des photographies',dict(sorted(licenses.items())),'licences.png')
chart('Répartition des 40 images',{name:sum(r['split']==s for r in rows) for name,s in [('Entraînement','train'),('Test','test')]},'repartition.png')
dims=[json.loads(r['dimensions']) for r in rows]
sizes=[min(d) for d in dims]
chart('Petit côté du fichier original sur Commons', {f'{n} à {n+999} px':sum(n<=v<n+1000 for v in sizes) for n in range(0,max(sizes)+1,1000)},'dimensions.png')
pairs=list(csv.DictReader((D/'doublons.csv').open()))
original=sum((D/'raw'/(r['index']+'.jpg')).is_file() for r in rows)
(D/'nettoyage.md').write_text(f"""# Nettoyage et provenance

La catégorie Zellij in Morocco de Commons a fourni {len(json.loads((C/'sources.json').read_text('utf8')))} candidats après filtrage. Les aperçus ont été examinés visuellement. Les vues générales, les portraits, les scènes d’atelier sans motif dominant et les reproductions incertaines ont été écartés. La recherche complémentaire Openverse n’a pas été incorporée.

## Sélection
{len(rows)} photographies retenues. Les fichiers bruts utilisés sont conservés sans modification. Le CSV distingue URL originale, URL effectivement téléchargée, dimensions originales et dimensions locales. Le petit côté original varie de {min(sizes)} à {max(sizes)} pixels, médiane {np.median(sizes):g} pixels. Les fichiers large*.jpg sont les versions Commons de 1 280 pixels de large. L’archivage pleine résolution est suivi séparément dans originaux.csv. Une case vide indique un original encore indisponible.

Chaque carré est défini par le centre relatif et la fraction du petit côté dans config/captions.txt. Correction EXIF puis réduction Lanczos. Le cadrage initial 128 a été élargi et le 202 remplacé par le 113 pour respecter 512 pixels minimum. Les surfaces anciennes peuvent montrer des éclats, des reflets et des déformations de perspective.

## Contrôles
Inspection visuelle des cadrages sur planche et des deux remplacements en pleine taille. Aucun filigrane manifeste repéré dans les carrés. Le contrôle visuel ne garantit pas la détection de marques discrètes. Variance minimale du laplacien sur niveaux de gris à 512 px de {min(float(r['sharpness']) for r in rows):.2f}, seuil de revue empirique 100. Ce seuil ne mesure pas à lui seul la qualité.

SHA-256 sur les fichiers bruts et les PNG. {len(rows)-len(set(r['sha256'] for r in rows))} doublon(s) brut(s) et {len(rows)-len(set(r['png_sha256'] for r in rows))} doublon(s) PNG. Le pHash utilise les 8 × 8 basses fréquences de la DCT sur une miniature de 32 × 32. Distance minimale de Hamming {min(int(p['distance_phash']) for p in pairs)} sur 64 pour {len(pairs)} paires. {sum(int(p['distance_phash'])<=8 for p in pairs)} paires au seuil de 8 bits. Voir doublons.csv. La vue 221 a été écartée avant calcul pour sa proximité visuelle avec 8. Les vues apparentées du palais Badi et de la médersa Ben Youssef sont regroupées par série avant tirage avec la graine 42. Le test porte sur des images distinctes et ne garantit pas des villes inédites.

Conserver ATTRIBUTIONS.md avec les images et respecter les conditions propres à chaque photographie. Les licences des photos ne déterminent pas à elles seules les conditions de diffusion des futurs poids.
""",'utf8')
print(original,licenses,min(sizes),max(sizes),np.median(sizes))
