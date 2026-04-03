import os
import numpy as np
import torch
from args import args
from augmentations import gen_augmented
from dataset_wav_12 import ConfusionMatrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
labels=['Normal','Crackle','Wheeze','both']
SPRS_CLASS_DICT = {'Normal' : 0, 'Fine Crackle' : 1, 'Wheeze' : 2, 'Coarse Crackle' : 3,'Wheeze+Crackle' : 4, 'Rhonchi' : 5, 'Stridor' : 6}
import time
from cb import CB_loss

def get_score(hits, counts, pflag=False):
    # normal accuracy
    sp = hits[0] / (counts[0] + 1e-10) * 100
    # abnormal accuracy
    se = sum(hits[1:]) / (sum(counts[1:]) + 1e-10) * 100
    sc = (sp + se) / 2.0

    if pflag:
        # print("************* Metrics ******************")
        print("S_p: {}, S_e: {}, Score: {}".format(sp, se, sc))

    return sp, se, sc
# colors_per_class = {
#     0 : [0, 0, 0],
#     1 : [255, 107, 107],
#     2 : [100, 100, 255],
#     3 : [16, 172, 132],
#     4 : [16, 172, 132],
#     5 : [16, 172, 132],
#     6 : [16, 172, 132],
# }
colors_per_class = {
    0: [0, 0, 0],      # Black
    1: [255, 107, 107], # Red
    2: [100, 100, 255], # Blue
    3: [16, 172, 132],  # Green
    4: [255, 165, 0],   # Orange
    5: [128, 0, 128],   # Purple
    6: [255, 255, 0],   # Yellow
}

def scale_to_01_range(x):
    # compute the distribution range
    value_range = (np.max(x) - np.min(x))

    # move the distribution so that it starts from zero
    # by extracting the minimal value from all its values
    starts_from_zero = x - np.min(x)

    # make the distribution fit [0; 1] by dividing by its range
    return starts_from_zero / value_range


def visualize_tsne_2(name, tsne, labels):

    # extract x and y coordinates representing the positions of the images on T-SNE plot
    tx = tsne[:, 0]
    ty = tsne[:, 1]

    # scale and move the coordinates so they fit [0; 1] range
    tx = scale_to_01_range(tx)
    ty = scale_to_01_range(ty)

    # visualize the plot: samples as colored points
    visualize_tsne_points_2(name, tx, ty, labels)


def visualize_tsne_points_2(name, tx, ty, labels):
    # initialize matplotlib plot
    fig = plt.figure()
    ax = fig.add_subplot(111)

    # for every class, we'll add a scatter plot separately
    for label in colors_per_class:
        # find the samples of the current class in the data
        indices = [i for i, l in enumerate(labels) if l == label]

        # extract the coordinates of the points of this class only
        current_tx = np.take(tx, indices)
        current_ty = np.take(ty, indices)

        # convert the class color to matplotlib format:
        # BGR -> RGB, divide by 255, convert to np.array
        color = np.array([colors_per_class[label][::-1]], dtype=np.float64) / 255
        if label==0:
        # add a scatter plot with the correponding color and label
            ax.scatter(current_tx, current_ty, s=1, c=color, label='N')
        elif label==1:
            ax.scatter(current_tx, current_ty, s=1, c=color, label='FC')
        elif label==2:
            ax.scatter(current_tx, current_ty, s=1, c=color, label='W')
        elif label==3:
            ax.scatter(current_tx, current_ty, s=1, c=color, label='CC')
        elif label==4:
            ax.scatter(current_tx, current_ty, s=1, c=color, label='WC')
        elif label==5:
            ax.scatter(current_tx, current_ty, s=1, c=color, label='R')
        elif label==6:
            ax.scatter(current_tx, current_ty, s=1, c=color, label='S')
    # build a legend using the labels we set previously
    # ax.set_title('t-SNE of model with FSFAN(d)')

    # build a legend using the labels we set previously
    #ax.legend(loc='best')
    ax.legend(loc='lower left', fontsize='small', markerscale=0.4)
    plt.show()
    
    
    t = round(time.time()*1000)
    t_str = time.strftime('%H_%M_%S',time.localtime(t/1000))
    
    img_path = './result/t-SNE/' + t_str + '_' + name + '_'  + '.png'
    # finally, show the plot
    fig.savefig(img_path, dpi=fig.dpi)


localtime = time.localtime(time.time())
str_time = f'{str(localtime.tm_year)}-{str(localtime.tm_mon)}-{str(localtime.tm_mday)}-{str(localtime.tm_hour)}-{str(localtime.tm_min)}'
save_label = str_time

def train_epoch(model, train_loader, train_transform, criterion, optimizer, scheduler, n_classes):
    
    # if args.dataset == 'ICBHI':
    #     TP = [0, 0, 0 ,0]
    #     GT = [0, 0, 0, 0]

    # # elif args.dataset == 'SPRS':
    # #     TP = [0, 0, 0 ,0]
    # #     GT = [0, 0, 0, 0]
    # elif args.dataset == 'SPRS':
    #     TP = [0, 0, 0, 0, 0]
    #     GT = [0, 0, 0, 0, 0]
    #     # FP = [0, 0, 0, 0, 0]
    TP = [0 for _ in range(n_classes)]
    GT = [0 for _ in range(n_classes)]

    K=1
    epoch_loss = 0.0
    model.train()

    for data, data_wav, target in train_loader:
        data, data_wav, target = data.to(args.device), data_wav.to(args.device), target.to(args.device)

        with torch.no_grad():
            data_aug = train_transform(data)
        optimizer.zero_grad()

        L = len(data_aug)
        D = L // K
        for i in range(K):
            data = data_aug[i*D:(i+1)*D]
            target = target[i*D:(i+1)*D]

            output = model(data, task='ft_avgtok')
            loss = criterion(output, target)
            
            epoch_loss += loss.item()

            _, labels_predicted = torch.max(output, dim=1)
        # output = model(data_aug,data_wav)
        # #loss=criterion[2](output['only_audio'],output['combine'],target)+criterion[1](output['ce_output'],target)
        # #both
        # # loss= 0.1*criterion[2](output['only_audio'],output['combine'],target)+criterion[1](output['ce_output'],target)
        # # # loss = criterion(output, target)
        # #only mel
        # loss=criterion[1](output['ce_output'],target)
        # # loss=CB_loss(target,output,[2063, 1215, 501, 363],4,"focal", 0.9, 1.0)
        # epoch_loss += loss.item()

        # _, labels_predicted = torch.max(output['ce_output'], dim=1)

            for idx in range(len(TP)):
                TP[idx] += torch.logical_and((labels_predicted==idx),(target==idx)).sum().item()
                GT[idx] += (target==idx).sum().item()
        
            loss.backward()
        optimizer.step()

    scheduler.step()

    epoch_loss = epoch_loss / len(train_loader)
    se = sum(TP[1:])/sum(GT[1:])
    sp = TP[0]/GT[0]
    icbhi_score = (se+sp)/2
    acc = sum(TP)/sum(GT)

    return epoch_loss, se, sp, icbhi_score, acc

def val_epoch(model, val_loader, val_transform, criterion, n_classes):
    # SNE_out = [None]
    # sne_labels = []
    # if args.dataset == 'ICBHI':
    #     TP = [0, 0, 0 ,0]
    #     GT = [0, 0, 0, 0]
    # # elif args.dataset == 'SPRS':
    # #     TP = [0, 0, 0 ,0]
    # #     GT = [0, 0, 0, 0]
    # elif args.dataset == 'SPRS':
    #     TP = [0, 0, 0, 0, 0]
    #     GT = [0, 0, 0, 0, 0]
    #     # FP = [0, 0, 0, 0, 0]

    TP = [0 for _ in range(n_classes)]
    GT = [0 for _ in range(n_classes)]
    K=1
    epoch_loss = 0.0

    model.eval()

    with torch.no_grad():

        for data, data_wav, target in val_loader:
            data, data_wav, target = data.to(args.device), data_wav.to(args.device), target.to(args.device)
            
            # output = model(val_transform(data),data_wav)
            # # loss = criterion(output, target)
            # # epoch_loss += loss.item()

            # _, labels_predicted = torch.max(output['ce_output'], dim=1)
            # sne_labels += list(target)
            # test_out=output['ce_output']
            # test_out=test_out.data.cpu().numpy()
            # if SNE_out[0] is not None:
            #     SNE_out[0] = np.concatenate((SNE_out[0], test_out))
            # else:
            #     SNE_out[0] = test_out 
            # for idx in range(len(TP)):
            #     TP[idx] += torch.logical_and((labels_predicted==idx),(target==idx)).sum().item()
            #     GT[idx] += (target==idx).sum().item()
            L = len(data)
            D = L // K
            for i in range(K):
                data = data[i*D:(i+1)*D]
                target = target[i*D:(i+1)*D]
                # output = model(val_transform(data), task='ft_cls')
                output = model(val_transform(data), task='ft_avgtok')
                loss = criterion(output, target)
                epoch_loss += loss.item()

                _, labels_predicted = torch.max(output, dim=1)

                for idx in range(len(TP)):
                    TP[idx] += torch.logical_and((labels_predicted==idx),(target==idx)).sum().item()
                    GT[idx] += (target==idx).sum().item()

    # epoch_loss = epoch_loss / len(val_loader)
    se = sum(TP[1:])/sum(GT[1:])
    sp = TP[0]/GT[0]
    icbhi_score = (se+sp)/2
    acc = sum(TP)/sum(GT)
    # tsne = TSNE(n_components=2).fit_transform(SNE_out[0])
    # visualize_tsne_2('test', tsne, sne_labels)
    return epoch_loss, se, sp, icbhi_score, acc

def train_ce_2(model, train_loader, val_loader, train_transform, val_transform, criterion, optimizer, epochs, scheduler, n_classes):

    train_losses = []; val_losses = []; train_se_scores = []; train_sp_scores = []; train_icbhi_scores = []; train_acc_scores = []; val_se_scores = []; val_sp_scores = []; val_icbhi_scores = []; val_acc_scores = []

    best_val_acc = 0
    best_icbhi_score = 0
    best_se = 0
    best_sp = 0
    best_epoch_acc = 0
    best_epoch_icbhi = 0
    start_time=time.time()
    for i in range(1, epochs+1):
        
        print(f"Epoch {i}")

        train_loss, train_se, train_sp, train_icbhi_score, train_acc = train_epoch(model, train_loader, train_transform, criterion, optimizer, scheduler, n_classes)
        train_losses.append(train_loss); train_se_scores.append(train_se); train_sp_scores.append(train_sp); train_icbhi_scores.append(train_icbhi_score); train_acc_scores.append(train_acc)
        print(f"Train loss : {format(train_loss, '.4f')}\tTrain SE : {format(train_se, '.4f')}\tTrain SP : {format(train_sp, '.4f')}\tTrain Acc : {format(train_acc, '.4f')}\tTrain Score : {format(train_icbhi_score, '.4f')}")

        val_loss, val_se, val_sp, val_icbhi_score, val_acc = val_epoch(model, val_loader, val_transform, criterion, n_classes)
        val_losses.append(val_loss); val_se_scores.append(val_se); val_sp_scores.append(val_sp); val_icbhi_scores.append(val_icbhi_score); val_acc_scores.append(val_acc)
        print(f"Val loss : {format(val_loss, '.4f')}\tVal SE : {format(val_se, '.4f')}\tVal SP : {format(val_sp, '.4f')}\tVal Acc : {format(val_acc, '.4f')}\tVal Score : {format(val_icbhi_score, '.4f')}")          
        #print(f"current best icbhi score is {format(best_icbhi_score, '.4f')} (se:{format(best_se, '.4f')} sp:{format(best_sp, '.4f')}) at epoch {best_epoch_icbhi}")
        if best_val_acc == 0:
            best_val_acc = val_acc

        if i == 1:
            best_icbhi_score = val_icbhi_score
            best_se = val_se
            best_sp = val_sp

        if best_icbhi_score < val_icbhi_score:
            best_epoch_icbhi = i
            best_icbhi_score = val_icbhi_score
            best_se = val_se
            best_sp = val_sp
            model_fname = os.path.join('/home/respiration/SYF/ssast/src/save', save_label)
            torch.save(model.state_dict(), model_fname)
            
        if best_val_acc < val_acc:
            best_epoch_acc = i
            best_val_acc = val_acc
    
        # if val_icbhi_score > 0.80 and val_icbhi_score < 0.87:
        #     model_fname = os.path.join('/home/respiration/SYF/ssast/src/save',f'{val_icbhi_score}')
        #     torch.save(model.state_dict(), model_fname)

    end_time=time.time()
    print('time',end_time-start_time)
    print(f"best icbhi score is {format(best_icbhi_score, '.4f')} (se:{format(best_se, '.4f')} sp:{format(best_sp, '.4f')}) at epoch {best_epoch_icbhi}")

    return train_losses, val_losses, train_se_scores, train_sp_scores, train_icbhi_scores, train_acc_scores, val_se_scores, val_sp_scores, val_icbhi_scores, val_acc_scores
