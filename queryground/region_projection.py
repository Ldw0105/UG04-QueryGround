"""Project dense visual tokens onto learned instance masks on the encoder device."""

import numpy as np
import torch


class ProjectedEncoder(torch.nn.Module):
    def __init__(self,encoder,data,device):
        super().__init__()
        self.encoder=encoder
        for dst,src in (('weight','weights'),('context','context'),('bias','bias')):
            self.register_buffer(dst,torch.from_numpy(data[src].astype(np.float32)).to(device))

    def forward(self,stem):
        pooled, grid = self.encoder(stem)
        local = grid.float() @ self.weight.T
        context = pooled.float() @ self.context.T + self.bias
        return pooled, local + context[:,None,None,:]


def install(model,path):
    with np.load(path,allow_pickle=False) as data:
        model['encoder']=ProjectedEncoder(model['encoder'],data,model['device']).eval()
        trusted=set(data['trusted'].tolist())
        model['region_classes']={n:i for i,n in enumerate(data['names'].tolist()) if n in trusted}
