"""Extract the authored marks onto white paper at the original pixel grid.
Art windows restrict hole filling to enclosed illustration/semantic-icon interiors.
All coordinates refer to the unscaled author PNGs, with origin at the upper left.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# These windows include the artwork outline, not the surrounding card or caption.
ART = {
    'problem': [
        (19,177,142,345),(341,211,457,357),(57,451,108,511),(54,531,115,596),
        (56,622,115,686),(598,103,720,228),(503,408,643,587),(538,604,610,695),
        (540,275,609,337),(628,275,697,337),(876,98,938,156),(877,365,936,424),
        (918,166,964,220),(1054,164,1128,217),(1203,168,1256,228),(1254,157,1297,201),
        (917,431,962,486),(958,425,1003,472),(1053,430,1128,481),(1211,431,1269,491),
        (1147,615,1189,671),(1454,104,1582,258),(1461,273,1586,441),
        (1596,279,1719,358),(1721,273,1771,323),(1458,489,1588,671),
        (1601,499,1719,584),(1716,508,1771,568)],
    'method': [
        (28,117,137,240),(131,112,217,189),(35,377,198,501),(239,408,341,510),
        (408,221,511,303),(540,219,665,303),(426,463,512,552),(574,460,671,556),
        (747,307,849,416),(1058,244,1133,324),(1137,245,1228,324),
        (1057,473,1135,547),(1136,477,1228,555),(1312,190,1374,255),
        (1300,331,1468,390),(1468,330,1620,390),(1316,496,1430,584),
        (1476,496,1580,592),(1718,121,1828,251),(1824,130,1917,216),
        (1747,334,1883,446),(1760,514,1863,602)]}

# Gradients in the broad directional arrows are meaningful, including their pale tails.
ARROWS = [
 [(201,370),(220,370),(220,345),(258,345),(258,370),(276,370),(239,398)],
 [(456,372),(487,372),(487,356),(518,382),(487,411),(487,395),(456,395)],
 [(811,372),(833,372),(833,356),(865,384),(833,413),(833,397),(811,397)],
 [(1314,275),(1420,275),(1420,258),(1448,285),(1420,313),(1420,297),(1314,297)],
 [(1314,515),(1420,515),(1420,500),(1448,527),(1420,555),(1420,539),(1314,539)]]


def enlarge(mask, size):
    return np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(size)))


def enclosed_art(rgb, name):
    protected = np.zeros(rgb.shape[:2], bool)
    for x,y,r,b in ART[name]:
        region = rgb[y:b,x:r]
        boundary = region.min(axis=2) < 154
        # Fill interiors bounded by ink. Start the flood in a padded exterior so
        # a cropped character touching the edge cannot seal unrelated paper in.
        boundary = np.pad(boundary, 2)
        boundary = Image.fromarray(np.uint8(boundary)*255)
        closed = boundary.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
        ImageDraw.floodfill(closed, (0,0), 128)
        solid = np.asarray(closed)[2:-2,2:-2] != 128
        protected[y:b,x:r] |= solid
    return protected


def flatten(image, name):
    rgb = np.asarray(image)
    low = rgb.min(axis=2)
    # Most authored marks contain a dark or saturated core. Allow lighter seeds
    # on the pastel frames, but exclude the unoutlined heading pills in Figure 1.
    seed = low < 185
    if name == 'problem':
        for x,r in [(27,450),(489,838),(872,1304),(1457,1785)]:
            seed[32:93,x:r] = low[32:93,x:r] < 115
    # Weak card outlines can be lighter than the title fills. Detect a narrow
    # colour trough against samples on BOTH sides, within authored frame bands.
    weak = np.zeros(low.shape, bool)
    sig = rgb.astype(np.int16)
    for dy,dx in [(0,3),(3,0),(2,2),(2,-2)]:
        a = np.roll(sig,(dy,dx),axis=(0,1)) - sig
        b = np.roll(sig,(-dy,-dx),axis=(0,1)) - sig
        weak |= (np.minimum(a,b).max(axis=2)>12) & (low<234)
    outlines = Image.new('L',image.size)
    pen = ImageDraw.Draw(outlines)
    frames = ([(14,22,461,726),(477,22,848,726),(862,22,1314,726),(1446,22,1795,726),
        (30,398,447,707),(41,444,434,515),(41,525,434,603),(41,614,434,695),
        (872,96,1302,347),(872,358,1302,713),(881,157,999,302),(1006,157,1179,302),
        (1185,157,1295,302),(881,424,999,561),(1006,424,1179,560),(1185,424,1295,561),
        (1585,102,1779,189),(1592,270,1773,363),(1597,486,1774,595),
        (501,591,825,708)] if name=='problem' else [(14,37,363,658),(374,37,981,658),
        (992,37,1268,658),(1278,37,1641,658),(1705,36,1929,658),(34,558,204,644),
        (587,739,1335,792),(1295,188,1624,447)])
    for x,y,r,b in frames:
        pen.rounded_rectangle((x-4,y-4,r+4,b+4),radius=17,outline=255,width=9)
    seed |= weak & (np.asarray(outlines)>0)
    near = enlarge(np.uint8(seed)*255, 5) > 0
    # Infer unprinted paper from light neighbours. Avoid transporting colour from
    # a character, dense text or a filled arrow into the background estimate.
    paper = np.asarray(image.filter(ImageFilter.MaxFilter(5)),dtype=np.float32)
    signal = rgb.astype(np.float32)
    depth = np.max(paper-signal,axis=2)
    dark = np.clip((183.-low.astype(float))/72.,0,1)
    coverage = np.maximum(np.clip((depth-6)/18,0,1), dark) * near
    # Estimate the counterfactual colour on white. Strong ink and enclosed art
    # keep the original colour. Weaker edge samples keep fractional coverage.
    lift = (255-paper) * np.clip((low.astype(float)-80)/120,0,1)[:,:,None]
    lifted = np.minimum(255,signal+lift)
    result = 255 - (255-lifted) * coverage[:,:,None]
    art = enclosed_art(rgb,name)
    result[art] = rgb[art]
    # Original lettering is often surrounded by a white keyline. Its outer edge
    # against the old pastel paper is not a second glyph outline. Retain the
    # immediate antialiased fringe of navy ink and clear the outer pastel echo.
    navy=(signal[:,:,0]<150) & (signal[:,:,1]<155) & (signal[:,:,2]>signal[:,:,0]+7)
    near_text=enlarge(np.uint8(navy)*255,13)>0
    letter_edge=enlarge(np.uint8(navy)*255,3)>0
    clear=near_text & ~letter_edge & (low>176) & ~art & (np.asarray(outlines)==0)
    result[clear]=255
    if name=='problem':
        mask=Image.new('1',image.size)
        draw=ImageDraw.Draw(mask)
        for poly in ARROWS: draw.polygon(poly,fill=1)
        arrow=np.asarray(mask)
        result[arrow] = rgb[arrow]
    else:
        # The last descender in 'compression' ends above the first dashed stroke.
        # Keep the green frame samples exposed between/beside the old glyphs.
        area=result[:53,1645:1777]; old=signal[:53,1645:1777]
        green=(old[:,:,1]-old[:,:,0]>16) & (old[:,:,1]-old[:,:,2]>15)
        area[~green]=255
        # The old caption interrupted the upper-left arc. Use the opposite arc
        # of this same frame for the exposed segment. The dash starts at y=53.
        result[30:53,1702:1779]=result[30:53,1855:1932][:,::-1].copy()
        # Solid coloured directional strokes must keep their tint even where the
        # middle of a broad stroke is lighter than a thin-outline detector expects.
        for x,y,r,b in [(10,685,1657,722),(1678,685,1934,722),(98,260,124,286),
                (98,361,124,394),(196,437,242,471),(321,251,397,462),
                (277,126,1029,143),(276,138,295,411),(1249,253,1298,288),
                (1253,364,1297,475),(1350,447,1380,500),(1512,447,1542,500),
                (1798,280,1826,333),(1798,486,1828,518),(1577,532,1693,550),
                (1676,392,1721,542),(867,395,894,432)]:
            orig=rgb[y:b,x:r]; zone=result[y:b,x:r]
            # Use only the substantial coloured strokes, never restore flat paper.
            coloured=(orig.max(axis=2).astype(int)-orig.min(axis=2)>47) & (orig.min(axis=2)<208)
            zone[coloured]=orig[coloured]
    return Image.fromarray(np.rint(result).astype('uint8'))
