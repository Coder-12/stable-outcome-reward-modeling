# Random-weight tiny OPT, invented token ids. Tests the ORIGINAL pooling code's behaviour. No real model, no dataset text.
import torch, transformers
from transformers import OPTConfig, OPTModel
print("transformers",transformers.__version__,"torch",torch.__version__)
def batch(rows,T=512):
    ids=torch.full((len(rows),T),1); m=torch.zeros(len(rows),T,dtype=torch.long)
    for i,r in enumerate(rows): ids[i,T-len(r):]=torch.tensor(r); m[i,T-len(r):]=1
    return ids,m
torch.manual_seed(0)
for impl in ("eager","sdpa"):
    ok=0; res={}
    for seed in range(5):
        torch.manual_seed(seed)
        cfg=OPTConfig(vocab_size=500,hidden_size=64,word_embed_proj_dim=64,num_hidden_layers=3,num_attention_heads=4,ffn_dim=128,max_position_embeddings=512,dropout=0.0,attention_dropout=0.0)
        cfg._attn_implementation=impl
        net=OPTModel(cfg).eval(); head=torch.nn.Linear(64,1)
        g=torch.Generator().manual_seed(seed)
        mk=lambda n:[2]+torch.randint(5,500,(n-1,),generator=g).tolist()
        a=mk(110); b=mk(110); c=mk(65); d=mk(190)
        ids,m=batch([a,b,c,d])
        with torch.no_grad():
            H=net(input_ids=ids,attention_mask=m).last_hidden_state
            seq=m.sum(1)-1
            s=head(H[:,seq]).squeeze(-1)
            res.setdefault("shape",tuple(s.shape))
            p=seq[0].item()
            first=[512-len(r) for r in (a,b,c,d)]
            res.setdefault("own index / first content position",[(int(x),y) for x,y in zip(seq,first)])
            pad=H[0,p]; res.setdefault("finite",[]).append(bool(torch.isfinite(H).all()))
            res.setdefault("|pad state a - pad state b| (same length, different text)",[]).append(round((H[0,p]-H[1,p]).norm().item(),6))
            res.setdefault("|final state a - final state b|",[]).append(round((H[0,-1]-H[1,-1]).norm().item(),4))
            res.setdefault("pad states identical across the padding of one row",[]).append(round((H[0,0]-H[0,p]).norm().item(),6))
            alone=net(*batch([a])).last_hidden_state
            s1=head(alone[:,m[:1].sum(1)-1]).squeeze(-1)
            res.setdefault("score shape batch of one",tuple(s1.shape))
            # order sensitivity at pad: reverse content tokens
            r=[a[0]]+a[1:][::-1]; Hr=net(*batch([r])).last_hidden_state
            res.setdefault("|pad state a - pad state reversed a|",[]).append(round((alone[0,p]-Hr[0,p]).norm().item(),6))
    print("==",impl)
    for k,v in res.items(): print("  ",k,v)
