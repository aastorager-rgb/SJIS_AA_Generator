"""Measured, sourced eye assemblies. Widths use the same renderer as matching."""
import hashlib,json
from feature_templates import advance,layout

STYLES=['혼합','실재 인물형','그림형']

def selected(record,style):
    return record['kind']!='eye' or style=='혼합' or record.get('style','illustrated')==('realistic' if style=='실재 인물형' else 'illustrated')

def row_roles(record):
    if record.get('row_roles'):return record['row_roles']
    n=len(record['rows'])
    if n==1:return ['lower' if record.get('part')=='iris_lower' else 'complete']
    return ['upper']+['middle']*(n-2)+['lower']

def widths(record,font):
    rows=layout(record,font);ws=[advance(font,r['text']) for r in rows]
    return dict(envelope=max(r['x']+w for r,w in zip(rows,ws)),row_widths=ws,
                row_x=[r['x'] for r in rows],row_width_sum=sum(ws))

def lower_signature(record,fonts):
    if record['kind']!='eye' or len(record['rows'])<2:return None
    results=[]
    for font in fonts:
        rows=[r for r,role in zip(layout(record,font),row_roles(record)) if role=='lower']
        if not rows:return None
        x=min(r['x'] for r in rows);y=min(r['row'] for r in rows)
        results.append([(r['row']-y,r['x']-x,r['text']) for r in rows])
    return json.dumps(results,ensure_ascii=False,separators=(',',':'))

def families(records,fonts):
    groups={}
    for record in records:
        sig=lower_signature(record,fonts)
        if sig is not None:groups.setdefault(sig,[]).append(record)
    result=[]
    for sig,items in groups.items():
        uppers={tuple((r['row'],r['x'],r['text']) for r,role in zip(layout(t,fonts[-1]),row_roles(t)) if role!='lower') for t in items}
        if len(uppers)<2:continue
        ident='lower_'+hashlib.sha256(sig.encode()).hexdigest()[:12]
        items.sort(key=lambda t:(widths(t,fonts[-1])['envelope'],t['id']))
        for t in items:t['lower_family']=ident
        result.append(dict(id=ident,signature=json.loads(sig),members=[t['id'] for t in items],
                           upper_variants=len(uppers),source_bodies=len({s.get('body_sha') for t in items for s in t.get('sources',[]) if s.get('body_sha')}),
                           width_min=widths(items[0],fonts[-1])['envelope'],width_max=widths(items[-1],fonts[-1])['envelope']))
    return sorted(result,key=lambda f:(f['width_min'],f['id']))

def character_roles9(records,font,style='혼합'):
    """Observed relative position; an annotation, not a gaze classifier."""
    result={}
    for t in records:
        if t['kind']!='eye' or not selected(t,style):continue
        rows=layout(t,font);w=widths(t,font)['envelope']
        for row,role in zip(rows,row_roles(t)):
            bands={'upper':[0],'middle':[1],'lower':[2],'complete':[0,1,2]}[role];x=row['x']
            for c in row['text']:
                cw=advance(font,c);col=0 if x+cw/2<w*.3 else 2 if x+cw/2>=w*.7 else 1
                if not c.isspace():result.setdefault(c,set()).update(3*b+col for b in bands)
                x+=cw
    return result
