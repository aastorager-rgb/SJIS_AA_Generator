"""Read Unicode cmap coverage from a TrueType/OpenType font without extra packages."""
import struct
from pathlib import Path

def supported_codepoints(path):
    data=Path(path).read_bytes()
    u16=lambda p:struct.unpack_from('>H',data,p)[0]
    u32=lambda p:struct.unpack_from('>I',data,p)[0]
    cmap=None
    for i in range(u16(4)):
        pos=12+16*i
        if data[pos:pos+4]==b'cmap':cmap=u32(pos+8);break
    if cmap is None:raise ValueError('폰트에 cmap 테이블이 없습니다.')
    result=set()
    for i in range(u16(cmap+2)):
        pos=cmap+4+i*8;platform=u16(pos);encoding=u16(pos+2)
        if platform!=0 and not(platform==3 and encoding in (1,10)):continue
        sub=cmap+u32(pos+4);fmt=u16(sub)
        if fmt==12:
            for j in range(u32(sub+12)):
                start,end,glyph=struct.unpack_from('>III',data,sub+16+12*j)
                result.update(range(start+(glyph==0),end+1))
        elif fmt==4:
            n=u16(sub+6)//2;ends=sub+14;starts=ends+2*n+2;deltas=starts+2*n;offsets=deltas+2*n
            for j in range(n):
                start=u16(starts+2*j);end=u16(ends+2*j);delta=u16(deltas+2*j);offset=u16(offsets+2*j)
                for cp in range(start,min(end,65534)+1):
                    glyph=u16(offsets+2*j+offset+2*(cp-start)) if offset else cp
                    if glyph or not offset:
                        glyph=(glyph+delta)&65535
                        if glyph:result.add(cp)
    if not result:raise ValueError('지원하는 Unicode cmap(format 4/12)을 찾지 못했습니다.')
    return result
