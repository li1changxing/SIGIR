import argparse
from itertools import chain
import torch
from timm.utils import AverageMeter
from torch.utils.data import DataLoader
import numpy as np
from datasets_dino import myDataset
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn
from model_v1.skt_encoder import SKT_Encoder
from model_v1.s3d_encoder import S3D_Encoder
import clip
from toolkits.sem_pro import Prototype
from eval import RetrievalEvaluation,evaluation_metric
from utils import eval_AP_inner, cosine_scheduler_loss, cosine_scheduler

clip_model, _ = clip.load('ViT-B/16', device="cuda")
tokenizer = clip.tokenize
def test(img_loader,skt_loader,model_skt,model_s3d):
    test_images = []
    test_sketches = []
    labels_images = []
    labels_sketches = []
    with torch.no_grad():
        for idx, (photo, label) in enumerate(tqdm(img_loader)):
            photo, label = photo.cuda(), label
            photo_reprs = model_s3d(photo).detach().cpu()
            for i in label:
                labels_images.append(i)

            test_images.append(photo_reprs)

        test_image_features = torch.cat(test_images).detach()
        labels_images = torch.tensor(labels_images)

        for idx, (sketch, label) in enumerate(tqdm(skt_loader)):
            sketch, label = sketch.cuda(), label
            sketch_reprs = model_skt(sketch).detach().cpu()
            for i in label:
                labels_sketches.append(i)
            test_sketches.append(sketch_reprs)

        test_sketch_features = torch.cat(test_sketches).detach()
        labels_sketches = torch.tensor(labels_sketches)

        labels_images = labels_images.numpy()
        labels_sketches = labels_sketches.numpy()

        print(test_image_features.shape, test_sketch_features.shape)
        test_image_features = F.normalize(test_image_features, dim=1, p=2)
        test_sketch_features = F.normalize(test_sketch_features, dim=1, p=2)

        i_map = RetrievalEvaluation(test_image_features.numpy(), test_sketch_features.numpy(),labels_images,labels_sketches,testMode=1)
       
    return i_map

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--root', type=str, default='../../autodl-tmp/')

    parser.add_argument('--dataset', type=str, default='SHREC2013')
    parser.add_argument('--txt', type=str, default="SHREC2013_labels.txt")
    parser.add_argument('--length', type=int, default=4096)

    # parser.add_argument('--dataset', type=str, default='SHREC2014')
    # parser.add_argument('--txt', type=str, default="SHREC2014_labels.txt")
    # parser.add_argument('--length', type=int, default=4096*2)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=57)
    parser.add_argument('--epoches', type=int, default=50)
    parser.add_argument('--dim', type=int, default=384)
    parser.add_argument("--lr", default=1e-4)
    parser.add_argument("--min_lr", default=1e-6)
    parser.add_argument("--weight_decay", default=0.04)
    parser.add_argument("--weight_decay_end", default=0.4)
    parser.add_argument("--warmup_epochs", default=0)

    args = parser.parse_args()
    return args

def main(args):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    dataset = myDataset(root=args.root+args.dataset+"/",label_txt=args.txt,length=args.length)

    parameter = torch.load(f'weights/model_teacher_{args.dataset}_best.pth')

    model_skt = SKT_Encoder(dataset.get_class_number())
    model_s3d = S3D_Encoder(dataset.get_class_number())

    model_s3d.load_state_dict(parameter["model_s3d"])

    # parameter = torch.load(f'weights/model_{args.dataset}_tmp.pth')
    # parameter = torch.load(f'weights/model_{args.dataset}_best.pth')
    # model_skt.load_state_dict(parameter["model_skt"])

    model_s3d = model_s3d.cuda()
    model_skt = model_skt.cuda()

    model_s3d.eval()
    for p in model_s3d.parameters():
        p.requires_grad = False

    for p in model_s3d.p_head.parameters():
        p.requires_grad = True

    prototype_txt = clip_model.encode_text(tokenizer(dataset.txt).cuda()).detach()
    prototype = Prototype(prototype_txt).cuda()

    cn_criterion = nn.CrossEntropyLoss().cuda()
    tri_criterion = nn.TripletMarginLoss(margin=0.1).cuda()
    optimizer_skt = torch.optim.AdamW(model_skt.parameters(),args.lr,weight_decay=args.weight_decay)
    optimizer_s3d = torch.optim.AdamW(model_s3d.p_head.parameters(),args.lr,weight_decay=args.weight_decay)
    fp16_scaler = torch.cuda.amp.GradScaler()

    data_loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=8, pin_memory=True, shuffle=False)
    s3d_set = myDataset(root=args.root+args.dataset+"/",label_txt=args.txt,split='test',m='s3d')
    skt_set = myDataset(root=args.root+args.dataset+"/",label_txt=args.txt,split='test',m='skt')
    s3d_loader = DataLoader(s3d_set, batch_size=16, num_workers=4, pin_memory=True,)
    skt_loader = DataLoader(skt_set, batch_size=16, num_workers=4, pin_memory=True,)

    l1 = AverageMeter()
    l2 = AverageMeter()
    l3 = AverageMeter()
    l4 = AverageMeter()
    l5 = AverageMeter()
    l6 = AverageMeter()


    # i_map = test(s3d_loader, skt_loader, model_skt.eval(), model_s3d.eval())
    model_skt.train()

    best = 0

    for epoch in range(1,args.epoches+1):
        l1.reset()
        l2.reset()
        l3.reset()
        l4.reset()
        l5.reset()
        l6.reset()
        for idx, (skt, s3d, neg, neg_skt, label, neg_label,neg_skt_label) in enumerate(tqdm(data_loader)):
            optimizer_skt.zero_grad()
            # optimizer_s3d.zero_grad()

            skt = skt.cuda()
            s3d = s3d.cuda()
            neg = neg.cuda()
            neg_skt = neg_skt.cuda()
            label = label.cuda()
            neg_label = neg_label.cuda()
            neg_skt_label = neg_skt_label.cuda()
            with torch.cuda.amp.autocast(fp16_scaler is not None):
                skt_features = model_skt(skt)
                s3d_features = model_s3d(s3d).detach()
                neg_features = model_s3d(neg).detach()
                neg_skt_features = model_skt(neg_skt)
                #triplet loss
                loss_tri = tri_criterion(skt_features,s3d_features,neg_features) + tri_criterion(skt_features,s3d_features,neg_skt_features)
                l3.update(loss_tri.item())
                #classification loss
                skt_features = torch.cat((skt_features,neg_skt_features),dim=0)
                s3d_features = torch.cat((s3d_features,neg_features),dim=0)
                skt_labels = torch.cat((label,neg_skt_label),dim=0)
                s3d_labels = torch.cat((label,neg_label),dim=0)

                skt_logits = model_skt.classifier(skt_features)
                loss_cls =  cn_criterion(skt_logits,skt_labels)
                l2.update(loss_cls.item())

                #prototype
                s3d_p = model_s3d.p_head(s3d_features)
                skt_p = model_s3d.p_head(skt_features)

                loss_skt_1, loss_skt_2 = prototype.forward_skt(skt_p,skt_labels)
                loss_s3d_1, loss_s3d_2 = prototype.forward_s3d(s3d_p,s3d_labels)

                # loss_cross = loss_skt_2 + loss_s3d_2
                # loss_sem   = loss_skt_1 + loss_s3d_1
                #
                loss_cross = loss_skt_2
                loss_sem   = loss_skt_1

                l5.update(loss_cross.item())
                l4.update(loss_sem.item())
                if epoch > 10:
                    loss_cross = loss_cross * 0.05
                loss = loss_cls + loss_tri + loss_cross + loss_sem
                l1.update(loss.item())

            fp16_scaler.scale(loss).backward()
            fp16_scaler.step(optimizer_skt)
            # fp16_scaler.step(optimizer_s3d)
            fp16_scaler.update()

        print(epoch,('[loss %4f] [cls %4f] [tri %4f] [sem %4f] [cro %4f]') % (l1.avg,l2.avg,l3.avg,l4.avg,l5.avg))

        save_dict = {
            "model_skt": model_skt.state_dict(),
            "skt": prototype.center_skt.cpu(),
            "s3d": prototype.center_s3d.cpu()
        }
        torch.save(save_dict, f'weights/model_{args.dataset}_tmp.pth')

        # if epoch >= 10 or epoch==1:
        if epoch >= 5:
            model_skt.eval()
            model_s3d.eval()
            i_map= test(s3d_loader, skt_loader, model_skt, model_s3d)
            model_skt.train()
            model_s3d.train()
            if best<i_map:
                best = i_map
                torch.save(save_dict, f'weights/model_{args.dataset}_best.pth')


if __name__ == '__main__':
    args = get_args()
    main(args)


# 0.852332280280665

# NN : 82.78
# FT : 85.06
# ST : 90.34
# EE : 39.24
# DCG : 90.65
# MAP : 86.85
# 84.3 87.0 90.4 44.2 91.7 88.1

# NN : 86.57
# FT : 86.06
# ST : 90.91
# EE : 44.88
# DCG : 92.71
# MAP : 88.09
