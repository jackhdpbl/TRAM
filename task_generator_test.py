# code is based on https://github.com/katerakelly/pytorch-maml
import torchvision
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torch
from torch.utils.data import DataLoader,Dataset
import random
import os
from PIL import Image,ImageEnhance
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data.sampler import Sampler

def imshow(img):
    npimg = img.numpy()
    plt.axis("off")
    plt.imshow(np.transpose(npimg,(1,2,0)))
    plt.show()

class Rotate(object):
    def __init__(self, angle):
        self.angle = angle
    def __call__(self, x, mode="reflect"):
        x = x.rotate(self.angle)
        return x

transformtypedict = dict(Brightness=ImageEnhance.Brightness, Contrast=ImageEnhance.Contrast,
                         Sharpness=ImageEnhance.Sharpness, Color=ImageEnhance.Color)

class ImageJitter(object):
    def __init__(self, transformdict):
        self.transforms = [(transformtypedict[k], transformdict[k]) for k in transformdict]

    def __call__(self, img):
        out = img
        randtensor = torch.rand(len(self.transforms))

        for i, (transformer, alpha) in enumerate(self.transforms):
            r = alpha * (randtensor[i] * 2.0 - 1.0) + 1
            out = transformer(out).enhance(r).convert('RGB')

        return out

def mini_imagenet_folders(source_data):
    if source_data=='DOTATRAIN':
        train_folder = '../datas/CDFSDATA/DOTAcdfs/DOTATRAIN/crops'
        test_folder = '../datas/CDFSDATA/DOTAcdfs/DOTATEST'
        test_folder1 = '../datas/CDFSDATA/DOTAcdfs/DIORTEST'
        test_folder2 = '../datas/CDFSDATA/DOTAcdfs/HRRSDTEST'
        test_folder3 = '../datas/CDFSDATA/DOTAcdfs/WHTEST'
        test_folder4 = '../datas/CDFSDATA/DOTAcdfs/VIEWTEST'
    if source_data=='DIORTRAIN':
        train_folder = '../datas/CDFSDATA/DIORcdfs/DIORTRAIN'
        test_folder = '../datas/CDFSDATA/DIORcdfs/DIORTEST'
        test_folder1='../datas/CDFSDATA/DIORcdfs/dotatest'
        test_folder2='../datas/CDFSDATA/DIORcdfs/HRRSDTEST'
        test_folder3='../datas/CDFSDATA/DIORcdfs/WHtest'
        test_folder4 = '../datas/CDFSDATA/DIORcdfs/xviewtest'
    if source_data=='HRRSDTRAIN':
        train_folder = '../datas/CDFSDATA/HRRSDcdfs/HRRSDTRAIN'
        test_folder = '../datas/CDFSDATA/XVIEWcdfs/HRRSDTEST'
        test_folder1='../datas/CDFSDATA/XVIEWcdfs/DIORTEST'
        test_folder2='../datas/CDFSDATA/XVIEWcdfs/DOTATEST'
        test_folder3='../datas/CDFSDATA/XVIEWcdfs/WHTEST'
        test_folder4 = '../datas/CDFSDATA/XVIEWcdfs/XVIEWTEST'
    if source_data=='WHTRAIN':
        train_folder = '../datas/CDFSDATA/NWPUcdfs/WHTRAIN'
        test_folder = '../datas/CDFSDATA/NWPUcdfs/WHTEST'
        test_folder1='../datas/CDFSDATA/NWPUcdfs/DIORTEST'
        test_folder2='../datas/CDFSDATA/NWPUcdfs/DOTATEST'
        test_folder3='../datas/CDFSDATA/NWPUcdfs/HRRSDTEST'
        test_folder4 = '../datas/CDFSDATA/NWPUcdfs/XVIEWTEST'
    if source_data=='XVIEWTRAIN':
        train_folder = '../datas/CDFSDATA/XVIEWcdfs/XVIEWTRAIN'
        test_folder = '../datas/CDFSDATA/XVIEWcdfs/XVIEWTEST'
        test_folder1='../datas/CDFSDATA/XVIEWcdfs/DIORTEST'
        test_folder2='../datas/CDFSDATA/XVIEWcdfs/DOTATEST'
        test_folder3='../datas/CDFSDATA/XVIEWcdfs/HRRSDTEST'
        test_folder4 = '../datas/CDFSDATA/XVIEWcdfs/WHTEST'

    metatrain_folders = [os.path.join(train_folder, label) \
                for label in os.listdir(train_folder) \
                if os.path.isdir(os.path.join(train_folder, label)) \
                ]
    metatest_folders = [os.path.join(test_folder, label) \
                for label in os.listdir(test_folder) \
                if os.path.isdir(os.path.join(test_folder, label)) \
                ]
    metatest_folders1 = [os.path.join(test_folder1, label) \
                for label in os.listdir(test_folder1) \
                if os.path.isdir(os.path.join(test_folder1, label)) \
                ]
    metatest_folders2 = [os.path.join(test_folder2, label) \
                for label in os.listdir(test_folder2) \
                if os.path.isdir(os.path.join(test_folder2, label)) \
                ]
    metatest_folders3 = [os.path.join(test_folder3, label) \
                for label in os.listdir(test_folder3) \
                if os.path.isdir(os.path.join(test_folder3, label)) \
                ]
    metatest_folders4 = [os.path.join(test_folder4, label) \
                         for label in os.listdir(test_folder4) \
                         if os.path.isdir(os.path.join(test_folder4, label)) \
                         ]

    random.seed(0)
    random.shuffle(metatrain_folders)
    random.shuffle(metatest_folders)
    random.shuffle(metatest_folders1)
    random.shuffle(metatest_folders2)
    random.shuffle(metatest_folders3)
    random.shuffle(metatest_folders4)
    return metatrain_folders,metatest_folders,metatest_folders1,metatest_folders2,metatest_folders3,metatest_folders4

class MiniImagenetTask(object):

    def __init__(self, character_folders, num_classes, train_num,test_num):

        self.character_folders = character_folders
        self.num_classes = num_classes
        self.train_num = train_num
        self.test_num = test_num

        class_folders = random.sample(self.character_folders,self.num_classes)
        labels = np.array(range(len(class_folders)))
        labels = dict(zip(class_folders, labels))
        samples = dict()

        self.train_roots = []
        self.test_roots = []
        for c in class_folders:

            temp = [os.path.join(c, x) for x in os.listdir(c)]
            samples[c] = random.sample(temp, len(temp))
            random.shuffle(samples[c])

            self.train_roots += samples[c][:train_num]
            self.test_roots += samples[c][train_num:train_num+test_num]

        self.train_labels = [labels[self.get_class(x)] for x in self.train_roots]
        self.test_labels = [labels[self.get_class(x)] for x in self.test_roots]

    def get_class(self, sample):
        return os.path.join(*sample.split('/')[:-1])

class FewShotDataset(Dataset):

    def __init__(self, task, split='train', transform=None, target_transform=None):
        self.transform = transform # Torch operations on the input image
        self.target_transform = target_transform
        self.task = task
        self.split = split
        self.image_roots = self.task.train_roots if self.split == 'train' else self.task.test_roots
        self.labels = self.task.train_labels if self.split == 'train' else self.task.test_labels

    def __len__(self):
        return len(self.image_roots)

    def __getitem__(self, idx):
        raise NotImplementedError("This is an abstract class. Subclass this class for your particular dataset.")

class MiniImagenet(FewShotDataset):

    def __init__(self, *args, **kwargs):
        super(MiniImagenet, self).__init__(*args, **kwargs)

    def __getitem__(self, idx):
        image_root = self.image_roots[idx]
        image = Image.open(image_root)
        image = image.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        label = self.labels[idx]
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label


class ClassBalancedSampler(Sampler):
    ''' Samples 'num_inst' examples each from 'num_cl' pools
        of examples of size 'num_per_class' '''

    def __init__(self, num_cl, num_inst,shuffle=True):

        self.num_cl = num_cl
        self.num_inst = num_inst
        self.shuffle = shuffle

    def __iter__(self):
        # return a single list of indices, assuming that items will be grouped by class
        if self.shuffle:
            batches = [[i+j*self.num_inst for i in torch.randperm(self.num_inst)] for j in range(self.num_cl)]
        else:
            batches = [[i+j*self.num_inst for i in range(self.num_inst)] for j in range(self.num_cl)]
        batches = [[batches[j][i] for j in range(self.num_cl)] for i in range(self.num_inst)]

        if self.shuffle:
            random.shuffle(batches)
            for sublist in batches:
                   random.shuffle(sublist)
        batches = [item for sublist in batches for item in sublist]
        return iter(batches)

    def __len__(self):
        return 1

class ClassBalancedSamplerOld(Sampler):
    ''' Samples 'num_inst' examples each from 'num_cl' pools
        of examples of size 'num_per_class' '''

    def __init__(self, num_per_class, num_cl, num_inst,shuffle=True):
        self.num_per_class = num_per_class
        self.num_cl = num_cl
        self.num_inst = num_inst
        self.shuffle = shuffle

    def __iter__(self):
        # return a single list of indices, assuming that items will be grouped by class
        if self.shuffle:
            batch = [[i+j*self.num_inst for i in torch.randperm(self.num_inst)[:self.num_per_class]] for j in range(self.num_cl)]
        else:
            batch = [[i+j*self.num_inst for i in range(self.num_inst)[:self.num_per_class]] for j in range(self.num_cl)]
        batch = [item for sublist in batch for item in sublist]

        if self.shuffle:
            random.shuffle(batch)
        return iter(batch)

    def __len__(self):
        return 1


def get_mini_imagenet_data_loader(task, num_per_class=1, split='train',shuffle = False,train_aug=False):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if train_aug:
        dataset = MiniImagenet(task,split=split,transform=transforms.Compose([transforms.Resize((224,224)),ImageJitter(dict(Brightness=0.4, Contrast=0.4, Color=0.4)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),normalize]))
    else:
        dataset = MiniImagenet(task, split=split, transform=transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor(),normalize]))

    if split == 'train':
        sampler = ClassBalancedSamplerOld(num_per_class,task.num_classes, task.train_num,shuffle=shuffle)

    else:
        sampler = ClassBalancedSampler(task.num_classes, task.test_num,shuffle=shuffle)

    loader = DataLoader(dataset, batch_size=num_per_class*task.num_classes, sampler=sampler)
    return loader
