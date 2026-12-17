from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'starter'))
from gn import infer
from rdt_core import predict, partition
torch.manual_seed(21)
torch.set_num_threads(1)
for dtype in (torch.float32,torch.float64):
    shape=(2,6,20)
    d,k=4,4
    h=torch.randn(*shape,k+1,d,dtype=dtype)
    p=partition(.03*torch.randn(*shape,k+1,d,d,dtype=dtype))
    def callback(l):
        return predict(h,p,l.unsqueeze(-2),True)
    truth=torch.rand(2,6,k,dtype=dtype)*1.35-.6
    y=callback(truth)[0]
    mask=torch.arange(20).expand(*shape)<torch.tensor([3,5,10,20,20,20])[:,None]
    l,c=infer(callback,y,mask,k)
    m,c2=infer(callback,torch.where(mask[...,None],y,1e3),mask,k)
    torch.testing.assert_close(m,l)
    torch.testing.assert_close(c,c2)
    assert (l-truth).abs().max()<.015
    print(dtype,'PASS masked contexts and synthetic noiseless recovery. max error',float((l-truth).abs().max()))
