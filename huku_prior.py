import json,math
from pathlib import Path
class HukuPrior:
    def __init__(self,path):
        data=json.loads(Path(path).read_text(encoding='utf-8'));self.data=data;self.chars=data['chars'];self.pairs=data['pairs']
        self.maxchar=max(self.chars.values(),default=1);self.pair_max={}
        for token,n in self.pairs.items():self.pair_max[token[0]]=max(self.pair_max.get(token[0],1),n)
    def frequency(self,c):return math.log1p(self.chars.get(c,0))/math.log1p(self.maxchar)
    def pair(self,a,b):
        n=self.pairs.get(a+b,0)
        return math.log1p(n)/math.log1p(self.pair_max.get(a,1)) if n else 0.
    def internal(self,token):
        return sum(self.pair(a,b) for a,b in zip(token,token[1:]))/max(1,len(token)-1)
