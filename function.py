import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import glob
import os
import scipy as sp
import scipy.stats
from methods import backbone
import torch.nn.functional as F
#关系网络的基本块
class RelationConvBlock(nn.Module):
  FWT = False
  def __init__(self, indim, outdim, padding = 0):
    super(RelationConvBlock, self).__init__()
    self.indim  = indim
    self.outdim = outdim
    if self.FWT:
      self.C      = backbone.Conv2d_fw(indim, outdim, 3, padding=padding)
      self.BN     = backbone.BatchNorm2d_fw(outdim, momentum=1, track_running_stats=False)
    else:
      self.C      = nn.Conv2d(indim, outdim, 3, padding = padding )
      self.BN     = nn.BatchNorm2d(outdim, momentum=1, affine=True, track_running_stats=False)
    self.relu   = nn.ReLU()
    self.pool   = nn.MaxPool2d(2)
    self.parametrized_layers = [self.C, self.BN, self.relu, self.pool]

    for layer in self.parametrized_layers:
      backbone.init_layer(layer)
    self.trunk = nn.Sequential(*self.parametrized_layers)

  def forward(self,x):
    out = self.trunk(x)
    return out
#关系网络
class RelationNetwork(nn.Module):
    """docstring for RelationNetwork"""
    def __init__(self,input_size,hidden_size,FEATURE_DIM):
        super(RelationNetwork, self).__init__()
        self.layer1=RelationConvBlock(indim=FEATURE_DIM*2,outdim=FEATURE_DIM,padding=1)
        self.layer2 = RelationConvBlock(indim=FEATURE_DIM, outdim=FEATURE_DIM, padding=1)
        self.fc1=nn.Linear(input_size,hidden_size)
        self.fc2 = nn.Linear(hidden_size,1)
    def forward(self,x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0),-1)
        out = F.relu(self.fc1(out))
        out = self.fc2(out)
        return out

#计算KLloss
def consistency_loss(scoresM1, scoresM2):
    matrix = torch.sum( F.softmax(scoresM1,dim=-1) * (F.log_softmax(scoresM1, dim=-1) - F.log_softmax(scoresM2,dim=-1)), 1)
    dis = torch.mean(matrix)
    return dis
#计算置信区间
def mean_confidence_interval(data, confidence=0.95):
    a = 1.0*np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * sp.stats.t._ppf((1+confidence)/2., n-1)
    return m,h

def calc_mean_std(feat, eps=1e-5):   #计算特征图逐通道均值和方差
    # eps is a small value added to the variance to avoid divide-by-zero.
    size = feat.data.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


class CELoss(nn.Module):
    ''' Cross Entropy Loss with label smoothing '''

    def __init__(self, label_smooth=None, class_num=5):
        super().__init__()
        self.label_smooth = label_smooth
        self.class_num = class_num

    def forward(self, pred, target):
        '''
        Args:
            pred: prediction of model output    [N, M]
            target: ground truth of sampler [N]
        '''
        eps = 1e-12

        if self.label_smooth is not None:
            # cross entropy loss with label smoothing
            logprobs = F.log_softmax(pred, dim=1)  # softmax + log
            target = F.one_hot(target, self.class_num)  # 转换成one-hot
            # implement 2
            target = torch.clamp(target.float(), min=self.label_smooth / (self.class_num - 1),
                                 max=1.0 - self.label_smooth)
            loss = -1 * torch.sum(target * logprobs, 1)

        else:
            # standard cross entropy loss
            loss = -1. * pred.gather(1, target.unsqueeze(-1)) + torch.log(torch.exp(pred + eps).sum(dim=1))

        return loss.mean()
#关系矩阵下的CELoss
class CELossSmatrix(nn.Module):
    ''' Cross Entropy Loss with label smoothing '''

    def __init__(self, label_smooth=None, class_num=5,true_num=None):
        super().__init__()
        self.label_smooth = label_smooth
        self.class_num = class_num
        self.true_num=true_num

    def forward(self, pred, target):
        '''
        Args:
            pred: prediction of model output    [N, M]
            target: ground truth of sampler [N]
        '''
        eps = 1e-12

        if self.label_smooth is not None:
            # cross entropy loss with label smoothing
            logprobs = F.log_softmax(pred, dim=1)  # softmax + log
            targets=[]
            for i in range(self.true_num):
                a=F.one_hot(torch.tensor(target).cuda(), int(self.class_num/self.true_num))
                targets.append(a)
            # implement 2
            #target=target+(self.label_smooth/(self.true_num-1))*correspond_matrix
            targets=torch.cat(targets,dim=0)
            targets = torch.clamp(targets.float(), min=0*self.label_smooth/(self.true_num-1),
                                 max=1.0 - self.label_smooth)

            loss = -1 * torch.sum(targets * logprobs, 1)

        else:
            # standard cross entropy loss
            loss = -1. * pred.gather(1, target.unsqueeze(-1)) + torch.log(torch.exp(pred + eps).sum(dim=1))

        return loss.mean()
#关系矩阵下的CELoss
class CELossQmatrix(nn.Module):
    ''' Cross Entropy Loss with label smoothing '''

    def __init__(self, label_smooth=None, class_num=5,true_num=None):
        super().__init__()
        self.label_smooth = label_smooth
        self.class_num = class_num
        self.true_num=true_num

    def forward(self, pred, target,correspond_matrix):
        '''
        Args:
            pred: prediction of model output    [N, M]
            target: ground truth of sampler [N]
        '''
        eps = 1e-12

        if self.label_smooth !=0:
            # cross entropy loss with label smoothing
            logprobs = F.log_softmax(pred, dim=1)  # softmax + log
            target = F.one_hot(target, self.class_num)  # 转换成one-hot
            # implement 2
            target=target+(self.label_smooth/(self.true_num-1))*correspond_matrix
            target = torch.clamp(target.float(), min=0*self.label_smooth/(self.true_num-1),
                                 max=1.0 - self.label_smooth)

            loss = -1 * torch.sum(target * logprobs, 1)

        else:
            # standard cross entropy loss
            CE=torch.nn.CrossEntropyLoss().cuda()
            loss=CE(pred,target)
            #loss = -1. * pred.gather(1, target.unsqueeze(-1)) + torch.log(torch.exp(pred + eps).sum(dim=1))

        return loss.mean()
def calc_mean_stdKL(feat, eps=1e-5):   #计算特征图逐通道均值和方差
    # eps is a small value added to the variance to avoid divide-by-zero.
    size = feat.data.size()
    assert (len(size) == 2)
    N, C = size[:2]
    feat_var = feat.var(dim=1) + eps
    feat_std = feat_var.sqrt().view(N,1)
    feat_mean = feat.mean(dim=1).view(N,1)
    return feat_mean, feat_std
#ADAIN
def adaptive_instance_normalization(mean1,var1,mean2,var2,feature):    #ADAIN 将内容图像风格转换为风格图像
    assert (mean1.size()== mean2.size())  #高宽维度一致
    assert (var1.size()==var2.size())
    size = feature.data.size()
    #style_mean, style_std = calc_mean_std(style_feat)
    #content_mean, content_std = calc_mean_std(content_feat)

    normalized_feature = (feature - mean1.expand(
        size)) / var1.expand(size)
    return normalized_feature* var2.expand(size) + mean2.expand(size)


def _calc_feat_flatten_mean_std(feat):
    # takes 3D feat (C, H, W), return mean and std of array within channels
    assert (feat.size()[0] == 3)
    assert (isinstance(feat, torch.FloatTensor))
    feat_flatten = feat.view(3, -1)
    mean = feat_flatten.mean(dim=-1, keepdim=True)
    std = feat_flatten.std(dim=-1, keepdim=True)
    return feat_flatten, mean, std

#画特征的伪彩色图
def drawpseudocolormap(feature_map,episode,sourcedomain,shot,mode=0):
    feature_map=feature_map.detach().cpu()
    h,w,c=feature_map.size()
    feature_map_mean=torch.mean(feature_map,dim=0)
    cmap=plt.get_cmap('hot')
    norm=mcolors.Normalize(vmin=torch.min(feature_map_mean),vmax=torch.max(feature_map_mean))
    fig,ax=plt.subplots(1,1)

    heatmap=ax.imshow(feature_map_mean,cmap=cmap,norm=norm)
    cbar=plt.colorbar(heatmap,ax=ax)
    cbar.set_label('Feature intensity',fontsize=18)
    cbar.ax.tick_params(labelsize=16)
    plt.xticks(size=16)
    plt.yticks(size=16)
    # if mode==0:
    #     ax.set_title('pseudo-color original shallow-layer feature visualization')
    # elif mode==1:
    #     ax.set_title('pseudo-color attacked shallow-layer feature visualization')
    # elif mode==2:
    #     ax.set_title('pseudo-color original final output feature visualization')
    # else:
    #     ax.set_title('pseudo-color attacked final output feature visualization')
    plt.savefig('./featuremapvisualizationDIORnew/featuremap'+str(sourcedomain)+str(shot)+'shot'+episode+'.pdf')


#加载预训练权重
def load_warmup_state(filename):
  print('  load pre-trained model file: {}'.format(filename))
  warmup_resume_file = get_resume_file(filename)
  print(' warmup_resume_file:', warmup_resume_file)
  tmp = torch.load(warmup_resume_file)
  if tmp is not None:
    state = tmp['state']
    state_keys = list(state.keys())
    for i, key in enumerate(state_keys):
      if 'feature.' in key:
        newkey = key.replace("feature.","")
        state[newkey] = state.pop(key)
      else:
        state.pop(key)
  else:
    raise ValueError(' No pre-trained encoder file found!')
  return state

def get_resume_file(checkpoint_dir, resume_epoch=-1):
  filelist = glob.glob(os.path.join(checkpoint_dir, '*.tar'))
  if len(filelist) == 0:
    return None
  filelist =  [ x  for x in filelist if os.path.basename(x) != 'best_model.tar' ]
  epochs = np.array([int(os.path.splitext(os.path.basename(x))[0]) for x in filelist])
  max_epoch = np.max(epochs)
  epoch = max_epoch if resume_epoch == -1 else resume_epoch
  resume_file = os.path.join(checkpoint_dir, '{:d}.tar'.format(epoch))
  return resume_file


def Ablation_Path_Process(PATH,ALPHA,BETA,SAMPLE_PAIR_NUM,ALLMATRIX):
    if PATH == "ablation/attackparam":
        PATH += "/"
        PATH += str(ALPHA)
        PATH += str(BETA)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)
    if PATH == "ablation/pairnum":
        PATH += "/"
        PATH += str(SAMPLE_PAIR_NUM)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)

    if PATH == "ablation/allmatrix":
        PATH += "/"
        PATH += str(ALLMATRIX)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)

    if PATH == "ablation1shot/attackparam":
        PATH += "/"
        PATH += str(ALPHA)
        PATH += str(BETA)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)
    if PATH == "ablation1shot/pairnum":
        PATH += "/"
        PATH += str(SAMPLE_PAIR_NUM)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)
    if PATH == "ablation1shot/lossweight":
        PATH += "/"
        PATH += str(WEIGHT_KL)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)

    if PATH == "ablation1shot/allmatrix":
        PATH += "/"
        PATH += str(ALLMATRIX)
        if os.path.exists(str("../miniimagenet/modelparam/" + str(PATH))):
            print("PATH EXISTS")
        else:
            os.mkdir(str("../miniimagenet/modelparam/" + str(PATH)))
            print("mkdir success PATH===" + PATH)
    return PATH

