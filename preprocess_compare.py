"""Reusable preprocessing comparison, independent of AA character scoring."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
from sjis_refined_pipeline import SJISPipeline,ROOT
from line_preprocessing import quality

VARIANTS=[('Ink Centerline',110,1.),('Soft AA Centerline',100,1.),('Soft AA Centerline',140,.7),
          ('Photo Structure',120,1.),('Photo Structure',155,1.3),('Photo Detail 018',105,.8),
          ('Semantic Photo 1',170,1.),('Semantic Photo 2',170,1.),('Dark Stroke + Color Boundary',100,1.)]

def compare(rgb,lines=30,font_size=16):
    pipe=SJISPipeline();pipe.configure(dict(font_size=font_size,row_height=font_size+2));items=[]
    for method,threshold,scale in VARIANTS:
        b=pipe.extract_lines(rgb,lines,method,threshold,scale,4,True)
        sk=pipe.process_thinning(b,.2,'Zhang-Suen')
        items.append((Image.fromarray(255-sk),dict(line_method=method,threshold=threshold,thickness=scale,**quality(sk))))
    out=Image.new('RGB',(1200,1440),'white');d=ImageDraw.Draw(out)
    font=ImageFont.truetype(str(ROOT/'Saitamaar.ttf'),16)
    for i,(im,meta) in enumerate(items):
        im=im.convert('RGB');im.thumbnail((390,430));x=i%3*400;y=i//3*480;out.paste(im,(x,y+45))
        d.text((x+5,y+3),f'{i+1}. {meta["line_method"]} {meta["threshold"]}/{meta["thickness"]}',font=font,fill='black')
        d.text((x+5,y+23),f'density={meta["skeleton_density"]:.3f}',font=font,fill='black')
    return out,[m for _,m in items]

if __name__=='__main__':
    import argparse
    from sjis_refined_pipeline import read_rgb
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--lines',type=int,default=30)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    im,meta=compare(read_rgb(a.input),a.lines);im.save(out/'comparison.png');(out/'settings.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
