import json, urllib.request, sys
from pathlib import Path
p=Path(__file__).parent
cfg=json.loads((p/'render-download.json').read_text())
urllib.request.urlretrieve(cfg['url'],p/'presentation.pdf')
print('PDF downloaded')
