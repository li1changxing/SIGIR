from torch.utils import data
import torchvision.transforms as transforms
import cv2
import random
import os
import torch
import numpy as np

def remove_white_space_image(img_np: np.ndarray, padding: int =10):
    """
    获取白底图片中, 物体的bbox; 此处白底必须是纯白色.
    其中, 白底有两种表示方法, 分别是 1.0 以及 255; 在开始时进行检查并且匹配
    对最大值为255的图片进行操作.
    三通道的图无法直接使用255进行操作, 为了减小计算, 直接将三通道相加, 值为255*3的pix 认为是白底.
    :param img_np:
    :return:
    """
    # if np.max(img_np) <= 1.0:  # 1.0 <= 1.0 True
    #     img_np = (img_np * 255).astype("uint8")
    # else:
    #     img_np = img_np.astype("uint8")

    h, w, c = img_np.shape
    img_np_single = np.sum(img_np, axis=2)
    Y, X = np.where(img_np_single < 255*3)  # max = 300
    ymin, ymax, xmin, xmax = np.min(Y), np.max(Y), np.min(X), np.max(X)
    img_cropped = img_np[max(0, ymin - padding):min(h, ymax + padding), max(0, xmin - padding):min(w, xmax + padding),
                  :]
    return img_cropped
def resize_image_by_ratio(img_np: np.ndarray, size: int):
    """
    按照比例resize
    :param img_np:
    :param size:
    :return:
    """
    # print(len(img_np.shape))
    if len(img_np.shape) == 2:
        h, w = img_np.shape
    elif len(img_np.shape) == 3:
        h, w, _ = img_np.shape
    else:
        assert 0

    ratio = h / w
    if h > w:
        new_img = cv2.resize(img_np, (int(size / ratio), size,))  # resize is w, h  (fx, fy...)
    else:
        new_img = cv2.resize(img_np, (size, int(size * ratio),))
    # new_img[np.where(new_img < 200)] = 0
    return new_img
def make_img_square(img_np: np.ndarray):
    if len(img_np.shape) == 2:
        h, w = img_np.shape
        if h > w:
            delta1 = (h - w) // 2
            delta2 = (h - w) - delta1

            white1 = np.ones((h, delta1)) * np.max(img_np)
            white2 = np.ones((h, delta2)) * np.max(img_np)

            new_img = np.hstack([white1, img_np, white2])
            return new_img
        else:
            delta1 = (w - h) // 2
            delta2 = (w - h) - delta1

            white1 = np.ones((delta1, w)) * np.max(img_np)
            white2 = np.ones((delta2, w)) * np.max(img_np)

            new_img = np.vstack([white1, img_np, white2])
            return new_img
    if len(img_np.shape) == 3:
        h, w, c = img_np.shape
        if h > w:
            delta1 = (h - w) // 2
            delta2 = (h - w) - delta1

            white1 = np.ones((h, delta1, c), dtype=img_np.dtype) * np.max(img_np)
            white2 = np.ones((h, delta2, c), dtype=img_np.dtype) * np.max(img_np)

            new_img = np.hstack([white1, img_np, white2])
            return new_img
        else:
            delta1 = (w - h) // 2
            delta2 = (w - h) - delta1

            white1 = np.ones((delta1, w, c), dtype=img_np.dtype) * np.max(img_np)
            white2 = np.ones((delta2, w, c), dtype=img_np.dtype) * np.max(img_np)

            new_img = np.vstack([white1, img_np, white2])
            return new_img

def rotate_image(image, angle):
    """
    旋转图片
    :param image: 输入图片
    :param angle: 旋转角度（正值为逆时针，负值为顺时针）
    :return: 旋转后的图片
    """
    height, width = image.shape[:2]
    center = (width // 2, height // 2)  # 旋转中心
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)  # 生成旋转矩阵
    rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))
    return rotated_image

class myDataset(data.Dataset):
    def __init__(self, root='../../autodl-tmp/SHREC2013/', label_txt="train_2014_part.txt", img_size=224, view=12, split='train', m='skt',length=4096):
        self.root = root
        self.length = length
        self.data_path = []
        if split == 'train':
            self.data = {}
        else:
            self.data = []
        self.label = []
        self.img_size = img_size
        self.view = view
        self.split = split
        self.m = m
        with open(label_txt) as f:
            lines = f.readlines()

        self.number_skt = 0
        self.number_3d  = 0
        self.names = []

        if split == 'train':
            for line in lines:
                path, label = line[:-1].rsplit(' ')
                # ../../ autodl - tmp / SHREC2014 / views / chair / M005950_ 0
                name = path.split('/')[-2]
                if [name,int(label)] not in self.names:
                    self.names.append([name,int(label)])
                    self.data[name] = {'id': int(label), 'skt': [], '3d': []}

                self.data[name]['3d'].append(path)
                self.number_3d += 1

            for name in self.data.keys():
                for item in os.listdir(root + "sketches/" + name + "/" + self.split):
                    self.data[name]['skt'].append(root + "sketches/" + name + "/" + self.split + "/" + item)
                    self.number_skt += 1

        else:
            if m == "skt":
                for line in lines:
                    path, label = line[:-1].rsplit(' ')
                    # ../../ autodl - tmp / SHREC2014 / views / chair / M005950_ 0
                    name = path.split('/')[-2]
                    if [name, int(label)] not in self.names:
                        self.names.append([name, int(label)])
                for name,label in self.names:
                    for item in os.listdir(root + "sketches/" + name + "/" + self.split):
                        self.data.append(root + "sketches/" + name + "/" + self.split + "/" + item)
                        self.number_skt += 1
                        self.label.append(int(label))

            else:
                for line in lines:
                    path, label = line[:-1].rsplit(' ')
                    # ../../ autodl - tmp / SHREC2014 / views / chair / M005950_ 0
                    self.data.append(path)
                    self.label.append(int(label))
                    self.number_3d += 1

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

        ])

        if split == 'train':
            self.txt = ['' for i in self.names]
            for name,label in self.names:
                s = "a photo of a "+name.lower()
                s = s.replace("_"," ")
                self.txt[int(label)] = s
        else:
            self.names = []

        print(f"Number of sketches : {self.number_skt}, 3d shapes : {self.number_3d}")

    def __len__(self):
        if self.split == 'train':
            if self.m == "seq":
                return len(self.label)
            return self.length
            # return len(self.data_path)
        else:
            return len(self.data)

    def get_class_number(self):
        return len(self.names)

    def get_pic(self,path, m = 'img'):
        img = cv2.imread(path)
        if m == 'img':
            img = cv2.resize(img, (self.img_size, self.img_size))
        else:
            img = remove_white_space_image(img)
            img = resize_image_by_ratio(img , self.img_size)
            img = make_img_square(img )
            if self.split == 'train':
                if random.random() >0.25:
                    if random.random() > 0.5:
                        img = rotate_image(img,random.choice([-90,90]))
                    else:
                        img = cv2.flip(img,1)

        img = self.transform(img)
        return img

    def get_neg(self,pos):
        neg = pos
        while neg == pos:
            neg = random.choice(self.names)[0]

        return neg

    def __getitem__(self, idx):
        if self.split == 'train':
            if self.m == "tea":
                name = random.choice(self.names)[0]
                label = self.data[name]['id']
                s3d_item = random.choice(self.data[name]['3d'])
                s3d = [self.get_pic(s3d_item + str(v).zfill(3) + ".png").unsqueeze(0) for v in range(1, 1 + self.view)]
                s3d = torch.cat(s3d, dim=0)
                return s3d, label,self.data[self.get_neg(name)]['id']

            else:
                start = -1

                if self.m == "seq":
                    name = self.label[idx]
                    label = self.data[name]['id']

                    skt = self.get_pic(random.choice(self.data[name]['skt']), m='skt')
                    s3d_item = self.data_path[idx]
                    s3d = [self.get_pic(s3d_item + str(v).zfill(3) + ".png").unsqueeze(0) for v in
                           range(1, 1 + self.view)]
                    s3d = torch.cat(s3d, dim=0)

                else:
                    name = random.choice(self.names)[0]
                    label = self.data[name]['id']

                    skt = self.get_pic(random.choice(self.data[name]['skt']),m='skt')

                    s3d_item = random.choice(self.data[name]['3d'])

                    s3d = [self.get_pic(s3d_item+str((v+start)%self.view+1).zfill(3)+".png").unsqueeze(0) for v in range(1,1+self.view)]
                    s3d = torch.cat(s3d,dim=0)

                neg_label= self.get_neg(name)
                neg = random.choice(self.data[neg_label]['3d'])
                neg_label = self.data[neg_label]['id']
                neg = [self.get_pic(neg+str((v+start)%self.view+1).zfill(3)+".png").unsqueeze(0) for v in range(1,1+self.view)]
                neg = torch.cat(neg,dim=0)
                #
                neg_skt_label = self.get_neg(name)
                neg_skt = self.get_pic(random.choice(self.data[neg_skt_label]['skt']))
                neg_skt_label = self.data[neg_skt_label]['id']

                return skt, s3d, neg, neg_skt, label, neg_label,neg_skt_label
                # return skt, s3d, neg, label, neg_label

        else:
            if self.m == 'skt':
                label = self.label[idx]
                skt = self.get_pic(self.data[idx],m='skt')

                return skt, label

            else:
                label = self.label[idx]
                s3d_item = self.data[idx]
                s3d = [self.get_pic(s3d_item + str(v).zfill(3) + ".png").unsqueeze(0) for v in range(1, 1 + self.view)]
                s3d = torch.cat(s3d, dim=0)
                return s3d,label

if __name__ == '__main__':
    dataset = myDataset(root='../../autodl-tmp/SHREC2014/',label_txt="train_2014_part.txt")
    skt, s3d, neg, neg_skt, label, neg_label,neg_skt_label = dataset[0]
    print(skt.shape, s3d.shape, neg.shape, neg_skt.shape, label, neg_label,neg_skt_label)

    dataset = myDataset(root='../../autodl-tmp/SHREC2014/',label_txt="test_2014_part.txt",split="test")
    skt, label  =dataset[0]
    print(skt.shape, label)

    dataset = myDataset(root='../../autodl-tmp/SHREC2014/',label_txt="test_2014_part.txt",split="test",m='s3d')
    skt, label  =dataset[0]
    print(skt.shape, label)
