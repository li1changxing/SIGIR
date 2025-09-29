import timm
import torch.nn as nn
from timm.models import VisionTransformer
from torchvision import models
from torchvision.models import resnet50, ResNet50_Weights, ResNet18_Weights, VGG16_Weights, AlexNet_Weights
from triton.interpreter.interpreter import torch


class SKT_Encoder(nn.Module):
    def __init__(self,n,backbone = 'vit_base_patch16_224',pretrain=True):
        super(SKT_Encoder,self).__init__()
        self.backbone=backbone
        if backbone == 'alexnet':
            self.model=models.alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
            self.feature_size = self.model.classifier[6].in_features
            del self.model.classifier[6]
        elif backbone == 'vgg16':
            self.model=models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
            self.feature_size = self.model.classifier[6].in_features
            del self.model.classifier[6]
        elif backbone == 'vgg19':
            self.model=models.vgg19(pretrained=pretrain)
            self.feature_size = self.model.classifier[6].in_features
            del self.model.classifier[6]
        elif backbone == 'resnet50':
            self.model=models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
            self.feature_size = self.model.fc.in_features
            self.model = nn.Sequential(*list(self.model.children())[:-1])
        elif backbone == 'vit_base_patch16_224':
            self.Transfomer: VisionTransformer = timm.create_model(backbone, pretrained=True)
            self.feature_size = 768

        if backbone != 'vit_base_patch16_224':
            self.mlp = nn.Linear(in_features=self.feature_size, out_features=768)

        self.classifier = nn.Linear(self.feature_size, n)
        self.p_head = nn.Linear(self.feature_size,512)


    def forward(self,x):
        if self.backbone == 'vit_base_patch16_224':
            x =  self.Transfomer.forward_features(x)[:,0]
            return x
        elif self.backbone == 'vgg16' or self.backbone == 'alexnet':
            x = self.model(x)
        elif self.backbone == 'resnet50':
            x = self.model(x)
            x = x.flatten(1)
        return self.mlp(x)

if __name__ == '__main__':
    data = torch.rand(4,3,224,224)
    model = SKT_Encoder(3,backbone='resnet50')
    output = model(data)
    print(output.shape)