import torch
from experiments.kr1k.p3j import OUT

def rms(path):
    state=torch.load(path,map_location='cpu',weights_only=True)['state']
    def scale(x):
        return x.square().mean().sqrt().item()
    z=state['codes'][1:]@state['feedback.weight'].T
    return dict(feedback=scale(z),position=scale(state['pos.weight']),behavior=scale(state['behavior.weight'][0]))

if __name__=='__main__':
    for path in OUT.glob('*_hy_bits.pt'):
        print(path.name,rms(path))
