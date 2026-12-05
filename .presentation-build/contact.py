from PIL import Image,ImageOps,ImageDraw
from pathlib import Path
p=Path(__file__).parent
files=sorted(p.glob('slide-*.png'))
assert len(files)==20, len(files)
for j in range(4):
    out=Image.new('RGB',(1440,1250),'#DFE5E9')
    d=ImageDraw.Draw(out)
    for k,f in enumerate(files[j*5:(j+1)*5]):
        img=ImageOps.contain(Image.open(f).convert('RGB'),(704,396))
        x=(k%2)*720;y=(k//2)*414+18
        out.paste(img,(x,y));d.text((x+4,y-15),f'Slide {j*5+k+1}',fill='black')
    out.save(p/f'contact-{j+1}.png')
