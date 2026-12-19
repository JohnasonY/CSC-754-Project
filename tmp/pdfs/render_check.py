import pypdfium2 as pdfium
from PIL import Image, ImageDraw
from pathlib import Path

base = Path(__file__).parent
doc = pdfium.PdfDocument(str(base / 'after.pdf'))
sheet = Image.new('RGB', (4 * 306, ((len(doc) + 3) // 4) * 420), 'white')
draw = ImageDraw.Draw(sheet)
for i, page in enumerate(doc):
    img = page.render(scale=1).to_pil().convert('RGB')
    img.save(base / f'page-{i+1}.png')
    img.thumbnail((300, 390))
    x, y = (i % 4) * 306, (i // 4) * 420
    sheet.paste(img, (x, y + 20))
    draw.text((x + 8, y + 4), str(i + 1), fill='black')
sheet.save(base / 'contact.png')
