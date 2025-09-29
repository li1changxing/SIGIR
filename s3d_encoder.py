import copy
import os

from timm.layers import trunc_normal_

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import timm
import torch
import torch.nn as nn
from timm.models import VisionTransformer
from torchvision import models
from torchvision.models import ResNet50_Weights, ResNet18_Weights, ResNet34_Weights


class S3D_Encoder(nn.Module):
    def __init__(self, num_classes, dim =512,backbone='resnet18',pretrain=True,use_gpu=True,view =12):
        super(S3D_Encoder, self).__init__()
        self._num_classes = num_classes
        self.use_gpu = use_gpu
        self.backbone = backbone
        self.view = view

        if backbone == 'alexnet':
            self.model=models.alexnet(pretrained=pretrain)
            self.feature_size = self.model.classifier[6].in_features
            del self.model.classifier[6]
        elif backbone == 'vgg16':
            self.model=models.vgg16(pretrained=pretrain)
            self.feature_size = self.model.classifier[6].in_features
            del self.model.classifier[6]
        elif backbone == 'vgg19':
            self.model=models.vgg19(pretrained=pretrain)
            self.feature_size = self.model.classifier[6].in_features
            del self.model.classifier[6]
        elif backbone == 'resnet50':
            self.model=models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.feature_size = self.model.fc.in_features
            self.model = nn.Sequential(*list(self.model.children())[:-2])
        elif backbone == 'resnet18':
            self.model=models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.feature_size = self.model.fc.in_features
            self.model = nn.Sequential(*list(self.model.children())[:-2])
        elif backbone == 'vit_base_patch16_224':
            self.model = timm.create_model('vit_base_patch16_224', pretrained=True)
            self.feature_size = 768

        if backbone == 'vit_base_patch16_224':
            self.cnn_block = nn.Sequential(
                nn.AdaptiveAvgPool2d((7,7)),
            )
        else:
            self.cnn_block = nn.Sequential(
                nn.Conv2d(self.feature_size, 768, kernel_size=1, stride=1),
                nn.BatchNorm2d(768),
                nn.ReLU(inplace=True),
            )



        self.Transfomer: VisionTransformer = timm.create_model('vit_base_patch16_224', pretrained=True)

        self.p_head = nn.Sequential(
            nn.Linear(768,dim)
        )

        self.classifier = nn.Linear(768, num_classes)

        self.num_patches = 49

        # self.spa_embed = nn.Parameter(torch.randn(1, self.num_patches, 768) * .02)
        # self.pos_embed = nn.Parameter(torch.randn(1, 1 + 12, 768) * .02)
        # trunc_normal_(self.pos_embed, std=.02)
        # trunc_normal_(self.spa_embed, std=.02)
        #

        spa_embed = copy.deepcopy(self.Transfomer.pos_embed.data)
        self.spa_embed = nn.Parameter(spa_embed[0][torch.tensor([i for i in range(1, 197)]).view(14, 14)[:7, :7].flatten(0)].unsqueeze(0))

        cls_embed = copy.deepcopy(self.Transfomer.pos_embed.data[0][0]).unsqueeze(0)
        pos_embed = copy.deepcopy(self.Transfomer.pos_embed.data[0][1:1+self.view])
        pos_encoding = copy.deepcopy(self.Transfomer.pos_embed.data[0][1:1+self.view])
        for i in range(1, self.view):
            pos_embed[:self.view - i] += pos_encoding[i:] / (i+1)
            pos_embed[self.view - i:] += pos_encoding[:i] / (i+1)
        pos_embed = torch.nn.functional.normalize(pos_embed, p=2, dim=-1)
        cls_embed = torch.nn.functional.normalize(cls_embed, p=2, dim=-1)
        pos_embed = torch.cat([cls_embed, pos_embed]).unsqueeze(0)
        self.pos_embed = nn.Parameter(pos_embed)

    def fusion(self,x):
        to_cat = []
        if self.Transfomer.cls_token is not None:
            to_cat.append(self.Transfomer.cls_token.expand(x.shape[0], -1, -1))
        if to_cat:
            x = torch.cat(to_cat + [x], dim=1)

        view_positional_encoding = self.pos_embed[:, 1:, :]
        view_positional_encoding = view_positional_encoding.repeat_interleave(self.num_patches, dim=1)

        cls_positional_encoding = self.pos_embed[:, :1, :]

        view_positional = torch.cat([cls_positional_encoding, view_positional_encoding], dim=1)

        x = x + view_positional
        x = self.Transfomer.patch_drop(x)
        x = self.Transfomer.norm_pre(x)
        x = self.Transfomer.blocks(x)
        x = self.Transfomer.norm(x)
        return x

    def forward(self, x):
        x = x.transpose(0, 1)
        view_pool = []

        for v in x:
            v = v.type(torch.cuda.FloatTensor)
            if self.backbone == 'vit_base_patch16_224':
                feature = self.model.forward_features(v)[:,1:]
                b,n,c = feature.shape
                feature = feature.view(b,14,14,c).permute(0,3,1,2)
                feature = self.cnn_block(feature)
                b, c, h, w = feature.shape
                feature = feature.view(b, c, h * w).transpose(1, 2)  #
                feature = feature.unsqueeze(0)
                view_pool.append(feature)
            else:
                feature = self.model(v)
                feature = self.cnn_block(feature)
                b,c,h,w = feature.shape
                feature = feature.view(b,c,h*w).transpose(1,2)  #
                feature = feature.unsqueeze(0)
                view_pool.append(feature)

        pooled_view = view_pool[0]
        for i in range(1, len(view_pool)):
            pooled_view = torch.cat((pooled_view, view_pool[i]),dim=0)  #

        pooled_view = pooled_view.transpose(0, 1)
        b,v,n,c = pooled_view.shape
        x = pooled_view.reshape(b,v*n,c)
        spatial_positional_encoding = self.spa_embed.repeat(self.view, 1, 1).view(1, self.view * self.num_patches, -1)
        x = x + spatial_positional_encoding
        x = self.fusion(x)[:, 0]
        return x


if __name__ == '__main__':
    import math
    data = torch.randn(4, 12, 3, 224, 224).cuda()
    model = S3D_Encoder(4, backbone = 'vit_base_patch16_224').cuda()
    output = model(data)
    print(output.shape)