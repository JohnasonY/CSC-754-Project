import json, urllib.request
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'source-progress.json').read_text(encoding='utf-8'))
for i,o in enumerate(d['tabs'][0]['inlineObjects'].values()):
    u=o['inlineObjectProperties']['embeddedObject']['imageProperties']['contentUri']
    urllib.request.urlretrieve(u,p/f'source-image-{i+1}.png')
    print(i+1)
