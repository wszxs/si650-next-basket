"""Basket encoder, adapted SASRec and autoregressive three-token generators."""
from stage3_common import *
import torch.nn as nn
import torch.nn.functional as F

class BasketEncoder(nn.Module):
    def __init__(self,n_items,codes=None,causal=False):
        super().__init__()
        d=CFG['model_dim'];self.causal=causal
        self.position=nn.Embedding(CFG['history_baskets'],d)
        self.norm=nn.LayerNorm(d);self.dropout=nn.Dropout(CFG['dropout'])
        layer=nn.TransformerEncoderLayer(d,CFG['heads'],CFG['feedforward_dim'],CFG['dropout'],batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,CFG['encoder_layers'],norm=nn.LayerNorm(d),enable_nested_tensor=False)
        if codes is None:
            self.item_embedding=nn.Embedding(n_items+1,d)
            self.code_embeddings=None
        else:
            self.register_buffer('codes',torch.as_tensor(codes,dtype=torch.long))
            self.code_embeddings=nn.ModuleList([nn.Embedding(int(codes[:,j].max()+1),d) for j in range(3)])
            self.unknown=nn.Parameter(torch.zeros(1,d))

    def item_weights(self):
        if self.code_embeddings is None:return self.item_embedding.weight
        known=sum(layer(self.codes[:,j]) for j,layer in enumerate(self.code_embeddings))/3
        return torch.cat([self.unknown,known],dim=0)

    def forward(self,items,offsets,lengths):
        batch=len(lengths);width=CFG['history_baskets']
        baskets=F.embedding_bag(items,self.item_weights(),offsets,mode='mean',include_last_offset=True)
        baskets=baskets.reshape(batch,width,-1)
        positions=torch.arange(width,device=items.device)
        pad=positions[None,:]>=lengths[:,None]
        x=self.dropout(self.norm(baskets+self.position(positions)[None,:,:]))
        causal=torch.triu(torch.ones(width,width,device=items.device,dtype=torch.bool),diagonal=1) if self.causal else None
        memory=self.encoder(x,mask=causal,src_key_padding_mask=pad)
        return memory,pad

class BasketSASRec(nn.Module):
    def __init__(self,n_items):
        super().__init__();self.history=BasketEncoder(n_items,causal=True)
    def scores(self,items,offsets,lengths):
        memory,_=self.history(items,offsets,lengths)
        last=memory[torch.arange(len(lengths),device=lengths.device),lengths-1]
        return last@self.history.item_embedding.weight[1:].T
    def loss(self,batch):
        logits=self.scores(*batch['history'])
        logp=F.log_softmax(logits.float(),dim=1)
        losses=-logp[batch['owner'],batch['target']-1]
        totals=torch.zeros(len(batch['lengths']),device=logits.device).index_add_(0,batch['owner'],losses)
        return (totals/batch['target_counts']).mean()

class CodeGenerator(nn.Module):
    def __init__(self,n_items,codes):
        super().__init__();self.history=BasketEncoder(n_items,codes=codes,causal=False)
        d=CFG['model_dim'];self.bos=nn.Parameter(torch.zeros(1,1,d))
        self.decoder_position=nn.Embedding(3,d)
        layer=nn.TransformerDecoderLayer(d,CFG['heads'],CFG['feedforward_dim'],CFG['dropout'],batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,CFG['decoder_layers'],norm=nn.LayerNorm(d))
        self.heads=nn.ModuleList([nn.Linear(d,int(codes[:,j].max()+1)) for j in range(3)])
        v0,v1,v2=[x.out_features for x in self.heads]
        root=torch.zeros(v0,dtype=torch.bool);pair=torch.zeros(v0,v1,dtype=torch.bool)
        leaf=torch.zeros(v0,v1,v2,dtype=torch.bool);lookup=torch.full((v0,v1,v2),-1,dtype=torch.long)
        for item,code in enumerate(codes,1):
            a,b,c=map(int,code);root[a]=True;pair[a,b]=True;leaf[a,b,c]=True;lookup[a,b,c]=item
        self.register_buffer('valid_root',root);self.register_buffer('valid_pair',pair)
        self.register_buffer('valid_leaf',leaf);self.register_buffer('item_lookup',lookup)

    def decode(self,memory,pad,prefix):
        b=len(memory);parts=[self.bos.expand(b,-1,-1)]
        for j in range(prefix.shape[1]):parts.append(self.history.code_embeddings[j](prefix[:,j])[:,None,:])
        x=torch.cat(parts,dim=1);width=x.shape[1]
        x=x+self.decoder_position(torch.arange(width,device=x.device))[None,:,:]
        causal=torch.triu(torch.ones(width,width,device=x.device,dtype=torch.bool),diagonal=1)
        return self.decoder(x,memory,tgt_mask=causal,memory_key_padding_mask=pad)

    def loss(self,batch):
        memory,pad=self.history(*batch['history'])
        codes=self.history.codes[batch['target']-1]
        owner=batch['owner']
        decoded=self.decode(memory[owner],pad[owner],codes[:,:2])
        losses=sum(F.cross_entropy(self.heads[j](decoded[:,j]).float(),codes[:,j],reduction='none') for j in range(3))
        totals=torch.zeros(len(batch['lengths']),device=memory.device).index_add_(0,owner,losses)
        return (totals/batch['target_counts']).mean()

    @torch.no_grad()
    def generate(self,history,beam_width=20):
        memory,pad=self.history(*history);batch=len(memory);device=memory.device
        prefixes=torch.empty(batch,1,0,dtype=torch.long,device=device)
        cumulative=torch.zeros(batch,1,device=device)
        for step in range(3):
            beams=prefixes.shape[1]
            mem=memory[:,None].expand(-1,beams,-1,-1).reshape(batch*beams,*memory.shape[1:])
            padding=pad[:,None].expand(-1,beams,-1).reshape(batch*beams,-1)
            pref=prefixes.reshape(batch*beams,step)
            hidden=self.decode(mem,padding,pref)[:,-1]
            logp=F.log_softmax(self.heads[step](hidden).float(),dim=-1).reshape(batch,beams,-1)
            if step==0:valid=self.valid_root[None,None,:]
            elif step==1:valid=self.valid_pair[prefixes[:,:,0]]
            else:valid=self.valid_leaf[prefixes[:,:,0],prefixes[:,:,1]]
            scores=(cumulative[:,:,None]+logp).masked_fill(~valid,float('-inf'))
            vocab=scores.shape[-1]
            k=min(beam_width,int(torch.isfinite(scores).flatten(1).sum(1).min().item()))
            cumulative,indices=scores.flatten(1).topk(k,dim=1)
            parent=torch.div(indices,vocab,rounding_mode='floor');token=indices%vocab
            gathered=prefixes.gather(1,parent[:,:,None].expand(-1,-1,step))
            prefixes=torch.cat([gathered,token[:,:,None]],dim=2)
        items=self.item_lookup[prefixes[:,:,0],prefixes[:,:,1],prefixes[:,:,2]]
        if not torch.isfinite(cumulative).all() or not (items>0).all():raise ValueError('Invalid constrained decoding output')
        return items,cumulative

def load_data():
    catalog=pd.read_parquet(ROOT/'data/processed/retail/catalog.parquet').sort_values('item_index')
    baskets=pd.read_parquet(ROOT/'data/processed/retail/baskets.parquet')
    by_id={row.basket_id:(row.customer_id,row.timestamp,list(row.item_indices)) for row in baskets.itertuples()}
    lookup=dict(zip(catalog.product_id,catalog.item_index));data={};audit={}
    for split in ['train','validation']:
        frame=pd.read_parquet(ROOT/f'data/processed/retail/{split}_samples.parquet')
        rows=[];truncated=unknown=total_history=0
        for row in frame.itertuples():
            historical=[by_id[x] for x in list(row.history_basket_ids)[-CFG['history_baskets']:]]
            assert historical and all(user==row.customer_id and t<row.target_time for user,t,_ in historical)
            histories=[items for _,_,items in historical]
            targets=[int(lookup[p]) for p in row.positive_product_ids]
            truncated+=len(row.history_basket_ids)>CFG['history_baskets']
            unknown+=sum(sum(x==0 for x in h) for h in histories)
            total_history+=sum(len(h) for h in histories)
            rows.append({'sample_id':row.sample_id,'history':histories,'targets':targets,
                'truth':set(row.target_product_ids),'customer_id':row.customer_id})
        data[split]=rows
        audit[split]={'samples':len(rows),'empty_positive_samples':sum(not r['targets'] for r in rows),
            'history_truncated_samples':truncated,'unknown_history_item_occurrences':int(unknown),
            'retained_history_item_occurrences':total_history,'within_basket_item_truncation':0}
    return catalog,data,audit

def collate(rows,device):
    items=[];offsets=[0];lengths=[];targets=[];owner=[];counts=[]
    for i,row in enumerate(rows):
        history=row['history'];lengths.append(len(history))
        for j in range(CFG['history_baskets']):
            if j<len(history):items.extend(history[j])
            offsets.append(len(items))
        targets.extend(row['targets']);owner.extend([i]*len(row['targets']));counts.append(len(row['targets']))
    lengths=torch.tensor(lengths,dtype=torch.long,device=device)
    return {'history':(torch.tensor(items,dtype=torch.long,device=device),torch.tensor(offsets,dtype=torch.long,device=device),lengths),
        'lengths':lengths,'target':torch.tensor(targets,dtype=torch.long,device=device),
        'owner':torch.tensor(owner,dtype=torch.long,device=device),'target_counts':torch.tensor(counts,device=device)}
