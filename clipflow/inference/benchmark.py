"""Device-only batch latency, synchronized, alternating order."""
import json
import time
import numpy as np
import torch
from experiments.kr27k.p11_eval import setup,params,arrays,prepare,slab
from clipflow.inference.cache import Fast
from clipflow.evaluation.replay import DEST


@torch.inference_mode()
def benchmark():
    setup()
    model,mean,scale=params('dcn',42,'frozen')
    model.eval()
    fast=Fast(model)
    data=slab('dcn',42,19113)
    batch=prepare(arrays(data,mean,scale),'frozen')
    inputs=[value[:128].cuda() for value in batch[:-1]]
    report={'device':torch.cuda.get_device_name(),'torch':torch.__version__}
    for size in (1,128):
        user,item,history,features,age=[value[:size] for value in inputs]
        cache=fast.prepare(user,history,age)
        paths={'original':lambda:model(user,item,history,features,age),
               'fast':lambda:fast(user,item,history,features,age),
               'cached':lambda:fast.score(cache,item,features)}
        predicted=[func() for func in paths.values()]
        for score in predicted[1:]:
            torch.testing.assert_close(score,predicted[0],atol=1e-4,rtol=1e-4)
            assert torch.equal(score.topk(10).indices,predicted[0].topk(10).indices)
        records={name:[] for name in paths}
        for trial in range(110):
            for name in np.roll(list(paths),trial%3):
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                paths[name]()
                torch.cuda.synchronize()
                if trial>=10:records[name].append((time.perf_counter_ns()-start)/1e6)
        report[str(size)]={name:np.percentile(samples,[50,95]).tolist() for name,samples in records.items()}
        report[str(size)]['max_error']=max(float((score-predicted[0]).abs().max()) for score in predicted)
    print(report)
    (DEST/'bench.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':benchmark()
