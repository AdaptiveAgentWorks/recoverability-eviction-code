"""Retouch two complete original illustrations in native, top-left pixel coordinates.
Run from any directory. Dependencies: Pillow, NumPy, Matplotlib (font files), ReportLab.
The SVGs embed the original raster plus local repairs and editable text.
"""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
from white_background import flatten
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FIG = Path(__file__).resolve().parents[1] / 'figures'
FONTS = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
INK = '#10183e'
ACCENT = '#194f77'


def uri(data):
    return 'data:image/png;base64,' + b64encode(data).decode('ascii')


class Retouch:
    def __init__(self, original, output):
        path = FIG / 'originals' / original
        self.original = Image.open(path).convert('RGB')
        self.image = flatten(self.original, output)
        self.name = output
        w, self.h = self.original.size
        self.svg = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg',
            'xmlns:xlink': 'http://www.w3.org/1999/xlink', 'width': str(w),
            'height': str(self.h), 'viewBox': f'0 0 {w} {self.h}'})
        ET.SubElement(self.svg, 'image', {'id': 'complete-original', 'width': str(w),
            'height': str(self.h), 'xlink:href': uri(path.read_bytes())})
        buffer = BytesIO()
        self.image.save(buffer, format='PNG')
        ET.SubElement(self.svg, 'image', {'id': 'white-paper-and-original-marks',
            'width': str(w), 'height': str(self.h), 'xlink:href': uri(buffer.getvalue())})
        scale = 468 / w
        self.pdf = Canvas(str(FIG / (output + '.pdf')), pagesize=(468, self.h * scale), invariant=1)
        self.pdf.scale(scale, scale)
        self.pdf.drawImage(ImageReader(self.image), 0, 0, w, self.h)

    def repair(self, name, box):
        # The underlying card or paper is pure white after background removal.
        x, y, right, bottom = box
        w, h = right - x, bottom - y
        patch = Image.new('RGB', (w,h), 'white')
        self.image.paste(patch, (x, y))
        self.pdf.drawImage(ImageReader(patch), x, self.h - bottom, w, h)
        buffer = BytesIO()
        patch.save(buffer, format='PNG')
        self.group = ET.SubElement(self.svg, 'g', {'id': name})
        ET.SubElement(self.group, 'image', {'x': str(x), 'y': str(y), 'width': str(w),
            'height': str(h), 'xlink:href': uri(buffer.getvalue())})

    def text(self, x, baseline, value, size, bold=False, color=INK):
        face = 'DejaVuSans-Bold' if bold else 'DejaVuSans'
        font = ImageFont.truetype(str(FONTS / (face + '.ttf')), size)
        ImageDraw.Draw(self.image).text((x, baseline), value, font=font, anchor='ms', fill=color)
        self.pdf.setFont(face, size)
        self.pdf.setFillColor(color)
        self.pdf.drawCentredString(x, self.h - baseline, value)
        ET.SubElement(self.group, 'text', {'x': str(x), 'y': str(baseline),
            'fill': color, 'font-family': 'DejaVu Sans', 'font-size': str(size),
            'font-weight': 'bold' if bold else 'normal', 'text-anchor': 'middle'}).text = value

    def save(self):
        self.pdf.save()
        self.image.save(FIG / (self.name + '.png'))
        ET.ElementTree(self.svg).write(FIG / (self.name + '.svg'), encoding='utf-8', xml_declaration=True)


def problem():
    fig = Retouch('problem_definition_en.png', 'problem')
    for name, top, bottom in [('choice-a', 238, 293), ('choice-b', 499, 555)]:
        fig.repair(name, (1013, top, 1173, bottom))
        fig.text(1093, top + 21, 'Hangzhou home', 18)
        fig.text(1093, top + 44, '→ Shanghai weekly', 16)
    fig.repair('query-boundary', (1345, 38, 1438, 153))
    fig.text(1391, 61, 'Delete', 23, True)
    fig.text(1391, 85, 'first', 23)
    fig.text(1391, 107, '↓', 22, False, ACCENT)
    fig.text(1391, 131, 'Reveal', 23, True)
    fig.text(1391, 154, 'query', 23)
    fig.save()


def method():
    fig = Retouch('method_framework_en.png', 'method')
    for name, box, center, baseline, step in [
        ('store-verdicts', (746, 204, 846, 285), 795, 228, 25),
        ('world-verdicts', (740, 521, 822, 593), 780, 541, 23)]:
        fig.repair(name, box)
        for i, verdict in enumerate(('full', 'partial', 'none')):
            fig.text(center, baseline + i * step, verdict, 21, verdict == 'partial')
    fig.repair('partial-only-recheck', (848, 319, 973, 381))
    fig.text(910, 345, 'Recheck', 23, True)
    fig.text(910, 371, 'partial only', 21)
    # Break only the rear stroke at each crossing. The original arrowheads stay in place.
    fig.repair('blue-under-green-upper', (998, 329, 1011, 335))
    fig.repair('blue-under-green-lower', (998, 348, 1011, 354))
    fig.repair('green-under-orange-upper', (1009, 477, 1021, 483))
    fig.repair('green-under-orange-lower', (1008, 496, 1021, 502))
    fig.save()


if __name__ == '__main__':
    for face in ('DejaVuSans', 'DejaVuSans-Bold'):
        pdfmetrics.registerFont(TTFont(face, str(FONTS / (face + '.ttf'))))
    problem()
    method()
