#import package
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from torchvision import models
import ResNet10
from function import calc_mean_std,CELoss,CELossQmatrix,CELossSmatrix,Ablation_Path_Process,load_warmup_state,adaptive_instance_normalization,consistency_loss,drawpseudocolormap,mean_confidence_interval,RelationNetwork,RelationConvBlock
import backbone_multiblock
import random
import numpy as np
import task_generator_test as tg
import argparse
import warnings
warnings.filterwarnings("ignore")
#experiment parameter
parser = argparse.ArgumentParser(description="One Shot Visual Recognition")
parser.add_argument("-f","--feature_dim",type = int, default =512)
parser.add_argument("-r","--relation_dim",type = int, default = 8)
parser.add_argument("-w","--class_num",type = int, default = 5)
parser.add_argument("-s","--sample_num_per_class",type = int, default =5)
parser.add_argument("-sp","--sample_pair_num",type = int, default = 5)
parser.add_argument("-e","--episode",type = int, default= 6000)
parser.add_argument("-t","--test_episode", type = int, default = 500)
parser.add_argument("-l","--learning_rate", type = float, default = 0.00005)
parser.add_argument("-g","--gpu",type=int, default=0)
parser.add_argument('--train_aug', action='store_true',  help='perform data augmentation or not during training ')
parser.add_argument("--save_index",type=int,default=0)
parser.add_argument("--source_data",type=str,default='DIORTRAIN')
parser.add_argument("--train_method",type=str,default='Qmatrix')
parser.add_argument("--model",type=str,default='ResNet18')
parser.add_argument("--path",type=str,default='attackmethod')
parser.add_argument("--allmatrix",type=int,default='0')
parser.add_argument("--alpha",type=int,default='0')
parser.add_argument("--beta",type=int,default='0')
parser.add_argument("--ratio",type=int,default='0')
parser.add_argument("--weight_kl",type=float,default='1')
args = parser.parse_args()
#fix random seed
seed=2023
print("set seed=%d"%seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
# Parameters Translation
FEATURE_DIM = args.feature_dim
RELATION_DIM = args.relation_dim
CLASS_NUM = args.class_num
SAMPLE_NUM_PER_CLASS = args.sample_num_per_class
SAMPLE_PAIR_NUM=args.sample_pair_num
EPISODE = args.episode
TEST_EPISODE = args.test_episode
LEARNING_RATE = args.learning_rate
ALL_MATRIX=args.allmatrix
GPU = args.gpu
ALPHA=args.alpha
BETA=args.beta
Ratio=args.ratio
SOURCE_DATA=args.source_data
PATH=args.path
INDEX=args.save_index
WEIGHT_KL=args.weight_kl

#ablation experienment path process
PATH=Ablation_Path_Process(PATH,ALPHA,BETA,SAMPLE_PAIR_NUM,ALL_MATRIX)
#测试指定数据集
#validate function
def testdataset(metatest_folders,feature_encoder,relation_network,episode,index,source_data):
    # test 1
    print("Testing...dataset"+str(index))
    accuracies = []
    for i in range(TEST_EPISODE):
        total_rewards = 0
        task = tg.MiniImagenetTask(metatest_folders, CLASS_NUM, SAMPLE_NUM_PER_CLASS, 5)
        S_dataloader = tg.get_mini_imagenet_data_loader(task, num_per_class=SAMPLE_NUM_PER_CLASS, split="train",
                                                             shuffle=False)
        Q_dataloader = tg.get_mini_imagenet_data_loader(task, num_per_class=5, split="test",
                                                           shuffle=False)

        S_images, S_labels = S_dataloader.__iter__().next()
        for Q_images, Q_labels in Q_dataloader:
            batch_size = Q_labels.shape[0]
            # calculate features
            S_features = feature_encoder(Variable(S_images).cuda(GPU))  # 5x64
            height = S_features.shape[2]
            weight = S_features.shape[3]
            S_features = S_features.view(CLASS_NUM, SAMPLE_NUM_PER_CLASS, FEATURE_DIM, height, weight)

            S_features = torch.sum(S_features, 1).squeeze(1)/SAMPLE_NUM_PER_CLASS
            Q_features = feature_encoder(Variable(Q_images).cuda(GPU))  # 20x64
            S_features_ext = S_features.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)

            Q_features_ext = Q_features.unsqueeze(0).repeat(1 * CLASS_NUM, 1, 1, 1, 1)
            Q_features_ext = torch.transpose(Q_features_ext, 0, 1)
            relation_pairs = torch.cat((S_features_ext, Q_features_ext), 2).view(-1, FEATURE_DIM * 2, height,
                                                                                         weight)
            relation_pairs = relation_pairs.cuda(GPU)
            relations = relation_network(relation_pairs).view(-1, CLASS_NUM)

            _, predict_labels = torch.max(relations.data, 1)

            rewards = [1 if predict_labels[j] == Q_labels[j] else 0 for j in range(batch_size)]

            total_rewards += np.sum(rewards)

        accuracy = total_rewards / 1.0 / CLASS_NUM / 5
        accuracies.append(accuracy)

    test_accuracy, h = mean_confidence_interval(accuracies)

    print("dataset"+str(index)+"test accuracy:", test_accuracy, "h:", h)

    if index==0:
        # save networks
        torch.save(feature_encoder.state_dict(), str(
            "../miniimagenet/modelparam/"+str(PATH)+"/feature encoder" + str(source_data) + "dataset" + str(index) +"_"+str(
                CLASS_NUM) + "way_" + str(episode) +"episode_"+ str(SAMPLE_NUM_PER_CLASS) + "shot.pkl"))
        torch.save(relation_network.state_dict(), str(
            "../miniimagenet/modelparam/"+str(PATH)+"/relationet" + str(source_data) + "dataset" + str(index) + "_"+str(
                CLASS_NUM) + "way_" + str(episode)+"episode_" + str(SAMPLE_NUM_PER_CLASS) + "shot.pkl"))

        print("save networks for episode:", episode)

    return test_accuracy

def main():
    # Step 1: init data folders
    print("init data folders")
    # init character folders for dataset construction
    metatrain_folders,metatest_folders,_,_,_,_= tg.mini_imagenet_folders(SOURCE_DATA)

    # Step 2: init neural networks
    print("init neural networks")
    #switch backbone
    if args.model == 'ResNet18':
        feature_encoder = models.resnet18(pretrained=True)
        feature_encoder = nn.Sequential(*list(feature_encoder.children())[:-2])
        print('load ResNet18 success')
    if args.model == 'ResNet10':
        feature_encoder = backbone_multiblock.ResNet10()
        feature_encoder = nn.Sequential(*list(feature_encoder.children())[0][:-2])
        state = load_warmup_state('modelparam')
        new_weight = feature_encoder.state_dict()
        net_dict = state
        for net_name, feature_name in zip(net_dict.keys(), new_weight.keys()):
            assert (new_weight[feature_name].shape == net_dict[net_name].shape)
            new_weight[feature_name] = net_dict[net_name]
        feature_encoder.load_state_dict(new_weight)
        print("load ResNet10 success")
    #relationnet classifier
    relation_network = RelationNetwork(FEATURE_DIM,RELATION_DIM,FEATURE_DIM)
    #cuda
    feature_encoder.cuda(GPU)
    relation_network.cuda(GPU)
    #optim and scheduler
    feature_encoder_optim = torch.optim.Adam(feature_encoder.parameters(),lr=LEARNING_RATE)
    feature_encoder_scheduler = StepLR(feature_encoder_optim,step_size=20000,gamma=0.5)
    relation_network_optim = torch.optim.Adam(relation_network.parameters(),lr=LEARNING_RATE)
    relation_network_scheduler = StepLR(relation_network_optim,step_size=20000,gamma=0.5)

    # Step 3: train   S---Support Set PQ--pseudo Query Set
    print("Training...")
    #param for restore best episode and accuracy
    hist_accuracy=0.0
    cur_episode=0
    for episode in range(EPISODE):
        #scheduler step
        feature_encoder_scheduler.step(episode)
        relation_network_scheduler.step(episode)

        # init dataset
        task = tg.MiniImagenetTask(metatrain_folders,CLASS_NUM,SAMPLE_NUM_PER_CLASS*SAMPLE_PAIR_NUM,0)
        S_dataloader = tg.get_mini_imagenet_data_loader(task,num_per_class=SAMPLE_NUM_PER_CLASS*SAMPLE_PAIR_NUM,split="train",shuffle=False,train_aug=args.train_aug)
        # sample datas
        S_images, S_labels = S_dataloader.__iter__().next()  # 25*3*84*84
        S_labels = S_labels.view(CLASS_NUM * SAMPLE_PAIR_NUM, SAMPLE_NUM_PER_CLASS)
        S_labels = S_labels[:, 0].cuda()
        PQ_labels = S_labels
        S_image_ext = S_images.view(CLASS_NUM * SAMPLE_PAIR_NUM, SAMPLE_NUM_PER_CLASS, S_images.shape[1], S_images.shape[2],S_images.shape[3])
        PQ_images= S_image_ext[:, torch.randint(0, SAMPLE_NUM_PER_CLASS, (1,)), :, :, :].squeeze(1)
        #control grad
        torch.nn.utils.clip_grad_norm(feature_encoder.parameters(),0.5)
        torch.nn.utils.clip_grad_norm(relation_network.parameters(),0.5)
        #devide Set
        if args.allmatrix!=1:
            choice = torch.randint(0, SAMPLE_PAIR_NUM, (1,))
            index = torch.range(0, SAMPLE_PAIR_NUM - 1) != choice
            S_images_choice = S_images.view(CLASS_NUM, SAMPLE_PAIR_NUM,SAMPLE_NUM_PER_CLASS, S_images.shape[1], S_images.shape[2],
                                                S_images.shape[3]).transpose(0, 1)[choice, :].squeeze(0)
        #get inter feature and output feature
        if args.allmatrix != 1:
            S_features_inter = nn.Sequential(*list(feature_encoder.children())[:-3])(Variable(S_images_choice.view(CLASS_NUM*SAMPLE_NUM_PER_CLASS, S_images.shape[1], S_images.shape[2],
                                                S_images.shape[3]).cuda(GPU)))
            PQ_features_inter = nn.Sequential(*list(feature_encoder.children())[:-3])(Variable(PQ_images).cuda(GPU))
            S_feat_size = S_features_inter.size()
            PQ_feat_size = PQ_features_inter.size()
        else:
            S_features_inter = nn.Sequential(*list(feature_encoder.children())[:-3])(Variable(S_images).cuda(GPU))
            PQ_features_inter = nn.Sequential(*list(feature_encoder.children())[:-3])(Variable(PQ_images).cuda(GPU))
            S_feat_size = S_features_inter.size()
            PQ_feat_size = PQ_features_inter.size()

        # calculate mean and var,translate style
        S_features_mean, S_features_var = calc_mean_std(S_features_inter)
        PQ_features_mean, PQ_features_var = calc_mean_std(PQ_features_inter)
        #define vars learnable and set grad true
        S_features_mean = torch.nn.Parameter(S_features_mean)
        S_features_var = torch.nn.Parameter(S_features_var)
        S_features_mean.requires_grad_()
        S_features_var.requires_grad_()

        PQ_features_mean = torch.nn.Parameter(PQ_features_mean)
        PQ_features_var = torch.nn.Parameter(PQ_features_var)
        PQ_features_mean.requires_grad_()
        PQ_features_var.requires_grad_()
        #normalized and expand compute graph
        PQ_features_normalized = (PQ_features_inter - PQ_features_mean.detach().expand(PQ_feat_size)) / PQ_features_var.detach().expand(PQ_feat_size)
        PQ_features_inter = PQ_features_normalized * PQ_features_var.expand(PQ_feat_size) + PQ_features_mean.expand(PQ_feat_size)
        S_features_normalized = (S_features_inter - S_features_mean.detach().expand(
            S_feat_size)) / S_features_var.detach().expand(S_feat_size)
        S_features_inter = S_features_normalized * S_features_var.expand(
            S_feat_size) + S_features_mean.expand(S_feat_size)
        #rest forward pass
        S_features = nn.Sequential(*list(feature_encoder.children())[-3:])(S_features_inter)
        PQ_features= nn.Sequential(*list(feature_encoder.children())[-3:])(PQ_features_inter)
        height = PQ_features.shape[2]
        weight = PQ_features.shape[3]
        if args.allmatrix == 1:
            S_features = S_features.view(CLASS_NUM*SAMPLE_PAIR_NUM, SAMPLE_NUM_PER_CLASS, FEATURE_DIM, height, weight)
            S_features = torch.mean(S_features, 1).squeeze(1)
        else:
            S_features = S_features.view(CLASS_NUM , SAMPLE_NUM_PER_CLASS, FEATURE_DIM, height, weight)
            S_features = torch.mean(S_features, 1).squeeze(1)
        # calculate relations
        if args.allmatrix==1:
            shufflelabel = torch.randperm(SAMPLE_PAIR_NUM * CLASS_NUM)
            S_features = S_features[shufflelabel, :, :, :]
            S_labels_shuffle = S_labels[shufflelabel]
            shufflelabelQuery=torch.randperm(SAMPLE_PAIR_NUM*CLASS_NUM)
            PQ_features = PQ_features[shufflelabel, :, :, :]
            PQ_labels_shuffle = PQ_labels[shufflelabel]
            PQ_features=PQ_features[shufflelabelQuery,:,:,:]
            PQ_labels_shuffle=PQ_labels_shuffle[shufflelabelQuery]
            correspond_matrix = torch.zeros(SAMPLE_PAIR_NUM * CLASS_NUM, SAMPLE_PAIR_NUM* CLASS_NUM)
            for i in range(SAMPLE_PAIR_NUM * CLASS_NUM):
                correspond_matrix[i, S_labels_shuffle == PQ_labels_shuffle[i]] = 1
            S_features = S_features.view(SAMPLE_PAIR_NUM * CLASS_NUM, FEATURE_DIM, height, weight)
            S_features_ext = S_features.unsqueeze(0).repeat(SAMPLE_PAIR_NUM * CLASS_NUM, 1, 1, 1, 1)
            PQ_features_ext = PQ_features.unsqueeze(0).repeat(SAMPLE_PAIR_NUM * CLASS_NUM, 1, 1, 1, 1)
            PQ_features_ext = torch.transpose(PQ_features_ext, 0, 1)
            relation_pairs = torch.cat((S_features_ext, PQ_features_ext), 2).view(-1, FEATURE_DIM * 2, height,
                                                                                             weight)
            relation_pairs = relation_pairs.cuda(GPU)
            relations = relation_network(relation_pairs).view(-1, SAMPLE_PAIR_NUM * CLASS_NUM)
            labelsm=(SAMPLE_PAIR_NUM-1)/(SAMPLE_PAIR_NUM+Ratio-1)
            CELS = CELossQmatrix(label_smooth=labelsm, class_num=SAMPLE_PAIR_NUM * CLASS_NUM,
                                 true_num=SAMPLE_PAIR_NUM).cuda()
            lossCE = CELS(relations, shufflelabelQuery.cuda(), correspond_matrix.cuda()) + torch.log(
                1 / torch.tensor(SAMPLE_PAIR_NUM))
        else:
            shufflelabel = torch.randperm(SAMPLE_PAIR_NUM * CLASS_NUM)
            S_labels_shuffle = S_labels[shufflelabel]
            shufflelabelQuery = torch.randperm(SAMPLE_PAIR_NUM * CLASS_NUM)
            PQ_labels_shuffle = PQ_labels[shufflelabel]
            PQ_labels_shuffle = PQ_labels_shuffle[shufflelabelQuery]
            correspond_matrix = torch.zeros(SAMPLE_PAIR_NUM * CLASS_NUM, SAMPLE_PAIR_NUM * CLASS_NUM)
            for i in range(SAMPLE_PAIR_NUM * CLASS_NUM):
                correspond_matrix[i, S_labels_shuffle == PQ_labels_shuffle[i]] = 1
            labelsm = (SAMPLE_PAIR_NUM - 1) / (SAMPLE_PAIR_NUM + Ratio-1)
            S_features_ext = S_features.unsqueeze(0).repeat(SAMPLE_PAIR_NUM* CLASS_NUM, 1, 1, 1, 1)
            PQ_features_ext = PQ_features.unsqueeze(0).repeat( CLASS_NUM, 1, 1, 1, 1)
            PQ_features_ext = torch.transpose(PQ_features_ext, 0, 1)
            relation_pairs = torch.cat((S_features_ext, PQ_features_ext), 2).view(-1, FEATURE_DIM * 2, height,
                                                                                  weight)
            relation_pairs = relation_pairs.cuda(GPU)
            relations = relation_network(relation_pairs).view(-1, CLASS_NUM)
            CE = nn.CrossEntropyLoss().cuda(GPU)
            lossCE=CE(relations,PQ_labels)
        # training
        feature_encoder.zero_grad()
        relation_network.zero_grad()
        lossCE.backward()
        #collect grad
        S_features_mean_grad = S_features_mean.grad.detach()
        S_features_var_grad = S_features_var.grad.detach()
        PQ_features_mean_grad = PQ_features_mean.grad.detach()
        PQ_features_var_grad = PQ_features_var.grad.detach()
        #定义超参数
        if ALPHA>0:
            alpha=0.05*torch.randint(1,ALPHA,(1,))
        elif ALPHA==0:
            alpha=0
        else:
            alpha = -0.05 * torch.randint(1, -ALPHA, (1,))
        alpha=torch.tensor(alpha,dtype=torch.float32).cuda(GPU).detach()
        alpha.requires_grad = True
        if BETA > 0:
            beta = 0.05*torch.randint(1,BETA,(1,))    #0,15
        elif BETA==0:
            beta=0
        else:
            beta= -0.05*torch.randint(1,-BETA,(1,))
        beta=torch.tensor(beta,dtype=torch.float32).cuda(GPU).detach()
        beta.requires_grad = True
        alpha1 = alpha
        alpha1.requires_grad = True
        beta1 = beta
        beta1.requires_grad = True
        #ori feature
        S_features_0=feature_encoder(Variable(S_images).cuda(GPU))
        S_features_0 = S_features_0.view(CLASS_NUM * SAMPLE_PAIR_NUM, SAMPLE_NUM_PER_CLASS, FEATURE_DIM, height,
                                               weight)
        S_features_0 = torch.sum(S_features_0, 1).squeeze(1)/SAMPLE_NUM_PER_CLASS
        S_features_0 = S_features_0[shufflelabel, :, :, :]
        S_features_0 = S_features_0.view(SAMPLE_PAIR_NUM * CLASS_NUM, FEATURE_DIM, height, weight)
        S_features_0_ext = S_features_0.unsqueeze(0).repeat(SAMPLE_PAIR_NUM* CLASS_NUM, 1, 1, 1, 1)
        PQ_features_0=feature_encoder(Variable(PQ_images).cuda(GPU))
        PQ_features_0 = PQ_features_0[shufflelabel, :, :, :]
        PQ_features_0 = PQ_features_0[shufflelabelQuery, :, :, :]
        PQ_features_0_ext = PQ_features_0.unsqueeze(0).repeat(SAMPLE_PAIR_NUM*CLASS_NUM, 1, 1, 1, 1)
        PQ_features_0_ext = torch.transpose(PQ_features_0_ext, 0, 1)
        relation_pairs0 = torch.cat((S_features_0_ext, PQ_features_0_ext), 2).view(-1, FEATURE_DIM * 2, height,
                                                                                         weight)
        relation_pairs0 = relation_pairs0.cuda(GPU)
        relations0 = relation_network(relation_pairs0).view(-1, SAMPLE_PAIR_NUM*CLASS_NUM)
        CELS = CELossQmatrix(label_smooth=labelsm, class_num=SAMPLE_PAIR_NUM*CLASS_NUM,true_num=SAMPLE_PAIR_NUM).cuda()
        loss0 = CELS(relations0, shufflelabelQuery.cuda(),correspond_matrix.cuda())

        #adv support set pairs
        #S feature
        S_features_inter_1= nn.Sequential(*list(feature_encoder.children())[:-3])(Variable(S_images).cuda(GPU)) #whole pics
        S_features_inter_1=S_features_inter_1.view(SAMPLE_PAIR_NUM*CLASS_NUM*SAMPLE_NUM_PER_CLASS, S_features_inter_1.shape[1],
              S_features_inter_1.shape[2], S_features_inter_1.shape[3])
        S_features_mean1, S_features_var1 = calc_mean_std(S_features_inter_1)

        if args.allmatrix!=1:
            S_features_mean1 = S_features_mean1.view(SAMPLE_PAIR_NUM * CLASS_NUM, SAMPLE_NUM_PER_CLASS,
                                                     S_features_inter_1.shape[1], 1, 1)
            S_features_var1 = S_features_var1.view(SAMPLE_PAIR_NUM * CLASS_NUM, SAMPLE_NUM_PER_CLASS,
                                                   S_features_inter_1.shape[1], 1, 1)
            S_features_mean_grad=PQ_features_mean_grad.unsqueeze(1)
            S_features_var_grad=PQ_features_var_grad.unsqueeze(1)
            S_features_mean_adv1 = S_features_mean1 + alpha * S_features_mean_grad.sign()  # 方差和均值的alpha是否可以不一样
            S_features_var_adv1 = S_features_var1 + beta * S_features_var_grad.sign()
        else:
            S_features_mean_adv1 = S_features_mean1 + alpha * S_features_mean_grad.sign()  # 方差和均值的alpha是否可以不一样
            S_features_var_adv1 = S_features_var1 + beta * S_features_var_grad.sign()
        S_features_inter_adv = adaptive_instance_normalization(S_features_mean1.detach().view(SAMPLE_PAIR_NUM*CLASS_NUM*SAMPLE_NUM_PER_CLASS,S_features_inter_1.shape[1],1,1),
                                                                     S_features_var1.detach().view(SAMPLE_PAIR_NUM*CLASS_NUM*SAMPLE_NUM_PER_CLASS,S_features_inter_1.shape[1],1,1),
                                                                     S_features_mean_adv1.view(SAMPLE_PAIR_NUM*CLASS_NUM*SAMPLE_NUM_PER_CLASS,S_features_inter_1.shape[1],1,1), S_features_var_adv1.view(SAMPLE_PAIR_NUM*CLASS_NUM*SAMPLE_NUM_PER_CLASS,S_features_inter_1.shape[1],1,1),
                                                                     S_features_inter_1)
        S_features_1 = nn.Sequential(*list(feature_encoder.children())[-3:])(S_features_inter_adv)
        S_features_1 = S_features_1.view(CLASS_NUM * SAMPLE_PAIR_NUM, SAMPLE_NUM_PER_CLASS, FEATURE_DIM,height,weight)
        S_features_1 = torch.mean(S_features_1, 1).squeeze(1)
        S_features_1 = S_features_1[shufflelabel, :, :, :]
        S_features_1 = S_features_1.view(SAMPLE_PAIR_NUM * CLASS_NUM, FEATURE_DIM, height, weight)
        S_features_1_ext = S_features_1.unsqueeze(0).repeat(SAMPLE_PAIR_NUM * CLASS_NUM, 1, 1, 1, 1)
        #PQ feature
        PQ_features_inter_1 = nn.Sequential(*list(feature_encoder.children())[:-3])(
            Variable(PQ_images).cuda(GPU))  # whole pics
        PQ_features_mean1, PQ_features_var1 = calc_mean_std(PQ_features_inter_1)
        PQ_features_mean1_adv = PQ_features_mean1 + alpha1 * PQ_features_mean_grad.sign()
        PQ_features_var1_adv = PQ_features_var1 + beta1 * PQ_features_var_grad.sign()
        PQ_features_inter_adv = adaptive_instance_normalization(PQ_features_mean1.detach(),
                                                                    PQ_features_var1.detach(),
                                                                    PQ_features_mean1_adv, PQ_features_var1_adv,
                                                                    PQ_features_inter_1)
        PQ_features_1 = nn.Sequential(*list(feature_encoder.children())[-3:])(PQ_features_inter_adv)
        PQ_features_1 = PQ_features_1[shufflelabel, :, :, :]
        PQ_features_1 = PQ_features_1[shufflelabelQuery, :, :, :]
        PQ_features_1_ext = PQ_features_1.unsqueeze(0).repeat(SAMPLE_PAIR_NUM * CLASS_NUM, 1, 1, 1, 1)
        PQ_features_1_ext = torch.transpose(PQ_features_1_ext, 0, 1)
        relation_pairs1 = torch.cat((S_features_1_ext, PQ_features_1_ext), 2).view(-1, FEATURE_DIM * 2, height,
                                                                                         weight)
        relation_pairs1 = relation_pairs1.cuda(GPU)
        relations1 = relation_network(relation_pairs1).view(-1, SAMPLE_PAIR_NUM*CLASS_NUM)
        loss1 = CELS(relations1, shufflelabelQuery.cuda(),correspond_matrix.cuda())+torch.log(1/torch.tensor(SAMPLE_PAIR_NUM))
        klloss = consistency_loss(relations1, relations0)
        loss =loss0+WEIGHT_KL*klloss
        feature_encoder.zero_grad()
        relation_network.zero_grad()
        loss.backward()

        # optim step
        feature_encoder_optim.step()
        relation_network_optim.step()
        S_features_mean.grad.zero_()
        S_features_var.grad.zero_()
        PQ_features_mean.grad.zero_()
        PQ_features_var.grad.zero_()

        #output log
        if (episode+1)%100 == 0:

                print("episode:",episode+1,"loss",loss.item())
                print("alpha:"+str(alpha.data)+"beta:"+str(beta.data))
                print("lossCE"+str(lossCE)+"loss0"+str(loss0)+"Klloss"+str(klloss),loss1-loss0)
        if (episode+1)%100 == 0:
                test_accuracy = testdataset(metatest_folders, feature_encoder, relation_network, episode,0,SOURCE_DATA)
                print("----------------------------------")
                if(test_accuracy>hist_accuracy):
                    hist_accuracy=test_accuracy
                    cur_episode=episode
                print("cur_episode:"+str(cur_episode))
        if(episode==EPISODE-1):
            os.rename(str(
            "../miniimagenet/modelparam/"+str(PATH)+"/relationet" + str(SOURCE_DATA) + "dataset" + str(INDEX) + "_"+str(
                CLASS_NUM) + "way_" + str(cur_episode)+"episode_" + str(SAMPLE_NUM_PER_CLASS) + "shot.pkl"),str(
            "../miniimagenet/modelparam/"+str(PATH)+"/relationet"+"best.pkl"))
            os.rename(str(
            "../miniimagenet/modelparam/"+str(PATH)+"/feature encoder" + str(SOURCE_DATA) + "dataset" + str(INDEX) +"_"+str(
                CLASS_NUM) + "way_" + str(cur_episode) +"episode_"+ str(SAMPLE_NUM_PER_CLASS) + "shot.pkl"),str(
            "../miniimagenet/modelparam/"+str(PATH)+"/feature encoder" + "best.pkl"))
            print("max_episode=:"+str(cur_episode))


if __name__ == '__main__':
    main()



