import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
def align_loss(x, y, alpha=2):
    '''
    https://github.com/SsnL/align_uniform/blob/master/align_uniform/__init__.py
    :param x:
    :param y:
    :param alpha:
    :return:
    '''
    return (x - y).norm(p=2, dim=1).pow(alpha).mean()

class Prototype(nn.Module):
    def __init__(self,prototype_txt, momentum=0.9,dim =512):
        super(Prototype, self).__init__()
        self.momentum = momentum

        prototype_skt = torch.zeros(prototype_txt.shape[0], dim).cuda()
        prototype_s3d = torch.zeros(prototype_txt.shape[0], dim).cuda()

        # self.register_buffer("center_skt", F.normalize(prototype_txt, p=2, dim=-1).float())
        # self.register_buffer("center_s3d", F.normalize(prototype_txt, p=2, dim=-1).float())

        self.register_buffer("center_skt", prototype_skt)
        self.register_buffer("center_s3d", prototype_s3d)
        self.register_buffer("center_txt", prototype_txt)
        self.center_txt /= self.center_txt.norm(p=2, dim=1, keepdim=True)
        self.fea_dim = dim
        self.cn = nn.CrossEntropyLoss()

    def class_loss(self,query, labels,tau=0.07):
        query = F.normalize(query, p=2, dim=-1)
        logits = torch.einsum('nc,ck->nk', [query, self.center_txt.detach().T])
        logits /= tau
        return self.cn(logits,labels)

    def sce_loss(self, x, y, alpha=2):
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)
        loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)
        loss = loss.mean()
        return loss

    def txt_pre(self):
        self.center_txt /= self.center_txt.norm(p=2, dim=1, keepdim=True)

    def forward(self, x, l,m="s3d"):
        class_in_batch = self.update_center(x, l, m)
        loss = align_loss(self.center_s3d[class_in_batch], self.center_skt[class_in_batch])
        return loss

    def forward_s3d(self,x,l):
        class_in_batch = self.update_center(x,l,"s3d")
        # return (self.class_loss(self.center_s3d[class_in_batch], class_in_batch),
        #         self.sce_loss(self.center_s3d[class_in_batch], self.center_skt[class_in_batch]))
        return (self.class_loss(x, l),
                self.sce_loss(self.center_s3d[class_in_batch], self.center_skt[class_in_batch]))


    def forward_skt(self,x,l):
        class_in_batch = self.update_center(x, l, "skt")
        return (self.class_loss(x, l),
                self.sce_loss(self.center_s3d[class_in_batch], self.center_skt[class_in_batch]))

    def update_center(self, x, l, modality):
        self.center_s3d = self.center_s3d.detach()
        self.center_skt = self.center_skt.detach()
        all_l=l
        classes_in_batch, sam2cls_idx, cl_sam_counts = torch.unique(all_l, return_counts=True, sorted=True, return_inverse=True)
        center_tmp = torch.zeros(len(classes_in_batch), self.fea_dim).cuda()
        for i, idx in enumerate(sam2cls_idx):
            center_tmp[idx] += x[i]
        center_tmp = center_tmp / cl_sam_counts.unsqueeze(1)

        if modality == 's3d':
            self.center_s3d[classes_in_batch] = self.center_s3d[classes_in_batch] * self.momentum + center_tmp * (1 - self.momentum)
            self.center_s3d[classes_in_batch] /= self.center_s3d[classes_in_batch].norm(p=2, dim=1, keepdim=True)
        else:
            self.center_skt[classes_in_batch] = self.center_skt[classes_in_batch] * self.momentum + center_tmp * (1 - self.momentum)
            self.center_skt[classes_in_batch] /= self.center_skt[classes_in_batch].norm(p=2, dim=1, keepdim=True)

        return classes_in_batch


if __name__ == '__main__':
    # data = torch.randn(32,384)
    cn = torch.nn.CrossEntropyLoss()
    query = torch.randn(25,384)
    key = torch.randn(25,384)

    logits = torch.einsum('nc,ck->nk', [query, key.detach().T])
    logits /= 0.7
    # labels: positive key indicators
    labels = torch.tensor([i for i in range(len(key))], dtype=torch.long)
    loss =  cn(logits, labels)
    print(loss)

    # print(displacement(data,data,a).shape)

