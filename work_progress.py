"""Phase-local progress; unknown work is indeterminate, never a made-up 95%."""
import time
class WorkProgress:
    def __init__(self,callback=lambda _:None):
        self.callback=callback;self.started=time.perf_counter();self.phase='';self.total=None;self.start=self.started;self.timings=[]
    def begin(self,name,total=None):
        now=time.perf_counter()
        if self.phase:self.timings.append(dict(stage=self.phase,seconds=now-self.start))
        self.phase=name;self.total=total;self.start=now;self.tick(0)
    def tick(self,current):
        elapsed=time.perf_counter()-self.start
        remaining=elapsed/current*(self.total-current) if self.total and current>=3 else None
        self.callback(dict(stage=self.phase,current=current,total=self.total,elapsed=elapsed,remaining=remaining))
    def finish(self):
        self.begin('완료',1);self.tick(1)
