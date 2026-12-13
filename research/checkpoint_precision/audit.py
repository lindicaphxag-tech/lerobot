"""Isolated CPU checkpoint precision reproduction (not a LeRobot runtime test)."""
import itertools
import torch
from safetensors.torch import save, load

def run():
    count = old_fail = new_fail = 0
    for dtype, mode, i in itertools.product([torch.float16, torch.bfloat16], ['mean_std', 'min_max'], range(32)):
        mean = torch.tensor([1.+(i+1)*1e-5, -.1234567], dtype=torch.float32)
        std = torch.tensor([.0002, .2345678])
        canonical = {'mean': mean, 'std': std, 'min': mean.clone(), 'max': mean+std}
        cache = {k: v.to(dtype) for k,v in canonical.items()}
        old = {k: v.float() for k,v in load(save(cache)).items()}
        new = load(save(canonical))
        x = mean+.000075
        def norm(s):
            if mode == 'mean_std':
                return (x-s['mean'])/(s['std']+1e-8)
            d = s['max']-s['min']
            return 2*(x-s['min'])/torch.where(d==0, 1e-8, d)-1
        ref = norm(canonical)
        old_fail += not torch.equal(norm(old), ref)
        new_fail += not torch.equal(norm(new), ref)
        count += 1
    assert old_fail > 0 and new_fail == 0
    print(dict(torch=torch.__version__, cases=count, legacy_changed=old_fail, candidate_changed=new_fail))

if __name__ == '__main__':
    run()
