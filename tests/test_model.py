import torch
from inform.model import MultiRegionInSARTransformer

def test_shapes():
    for d,heads,layers,ff,z,expected in [(128,8,4,256,64,575041),(256,8,6,1024,128,4910721)]:
        m=MultiRegionInSARTransformer(20,d,heads,layers,ff,z)
        assert sum(p.numel() for p in m.parameters())==expected
        m.eval()
        with torch.inference_mode():
            a,b=m(torch.randn(2,5),torch.randn(2,5,20),torch.ones(2,5,dtype=torch.bool),torch.ones(2,5,dtype=torch.bool))
        assert a.shape==(2,5) and b.shape==(2,z)
