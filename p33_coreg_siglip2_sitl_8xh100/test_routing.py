import torch
from routing import MODES, IO, FULL, encoder_cotangent

def test():
    torch.manual_seed(4)
    enc=torch.nn.Linear(5,4).double(); net=torch.nn.Linear(4,9).double()
    x=torch.randn(8,5,dtype=torch.double); eps=torch.randn(8,4,dtype=torch.double); t=torch.rand(8,1,dtype=torch.double)
    tgt=torch.randn(8,5,dtype=torch.double); teacher=torch.randn(8,4,dtype=torch.double)
    beta,lam=.03,.5
    def losses(ci,ct):
        a,b=net((1-t)*ci+t*eps).split([5,4],-1)
        return (a-tgt).square().mean(),(b-(eps-ct)).square().mean(),(b-teacher).square().mean()
    def zero(): enc.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
    for repa_to_enc in (False, True):
        for mode in MODES:
            zero(); mu=enc(x); ci=mu.detach().requires_grad_(); ct=mu.detach().requires_grad_()
            img,sem,repa=losses(ci,ct)
            cot,info=encoder_cotangent(mode,ci,ct,img,sem,repa,beta,lam,True,repa_to_encoder=repa_to_enc)
            assert info['repa_to_encoder'] is repa_to_enc
            (img+beta*sem+lam*repa).backward(); assert all(p.grad is None for p in enc.parameters())
            mu.backward(cot)
            actual=[p.grad.clone() for p in list(enc.parameters())+list(net.parameters())]
            zero(); mu=enc(x); img,sem,_=losses(mu if mode not in IO else mu.detach(),mu if mode in FULL else mu.detach())
            # image path live; REPA live iff repa_to_enc; semantic input live iff not IO; target live iff FULL
            img=losses(mu,mu.detach())[0]
            repa=losses(mu if repa_to_enc else mu.detach(),mu.detach())[2]
            (img+beta*sem+lam*repa).backward()
            for a,p in zip(actual,list(enc.parameters())+list(net.parameters())): torch.testing.assert_close(a,p.grad)
            print(f"{mode} (repa_to_encoder={repa_to_enc}) PASS: exact encoder and denoiser gradient parity")
if __name__=='__main__': test()
