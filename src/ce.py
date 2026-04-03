
import torch
from args import args
import time
import os
localtime = time.localtime(time.time())
str_time = f'{str(localtime.tm_year)}-{str(localtime.tm_mon)}-{str(localtime.tm_mday)}-{str(localtime.tm_hour)}-{str(localtime.tm_min)}'
save_label = str_time
def train_epoch(model, train_loader, train_transform, criterion, optimizer, scheduler, n_classes, K=1):
    
    TP = [0 for _ in range(n_classes)]
    GT = [0 for _ in range(n_classes)]

    epoch_loss = 0.0

    model.train()

    # for batch_data, batch_target in train_loader:
    for batch_data, batch_target, _ in train_loader:
        batch_data, batch_target = batch_data.to(args.device), batch_target.to(args.device)

        with torch.no_grad():
            batch_data_t = train_transform(batch_data)
        
        optimizer.zero_grad()

        L = len(batch_data_t)
        D = L // K
        for i in range(K):
            data = batch_data_t[i*D:(i+1)*D]
            target = batch_target[i*D:(i+1)*D]

            output = model(data, task='ft_cls')
            loss = criterion(output, target)
            
            epoch_loss += loss.item()

            _, labels_predicted = torch.max(output, dim=1)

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

def val_epoch(model, val_loader, val_transform, criterion, n_classes, K=1):

    TP = [0 for _ in range(n_classes)]
    GT = [0 for _ in range(n_classes)]

    epoch_loss = 0.0

    model.eval()

    with torch.no_grad():

        # for batch_data, batch_target in val_loader:
        for batch_data, batch_target, _ in val_loader:
            batch_data, batch_target = batch_data.to(args.device), batch_target.to(args.device)
            
            L = len(batch_data)
            D = L // K
            for i in range(K):
                data = batch_data[i*D:(i+1)*D]
                target = batch_target[i*D:(i+1)*D]

                output = model(val_transform(data), task='ft_cls')
                loss = criterion(output, target)
                epoch_loss += loss.item()

                _, labels_predicted = torch.max(output, dim=1)

                for idx in range(len(TP)):
                    TP[idx] += torch.logical_and((labels_predicted==idx),(target==idx)).sum().item()
                    GT[idx] += (target==idx).sum().item()


    epoch_loss = epoch_loss / len(val_loader)
    se = sum(TP[1:])/sum(GT[1:])
    sp = TP[0]/GT[0]
    icbhi_score = (se+sp)/2
    acc = sum(TP)/sum(GT)

    return epoch_loss, se, sp, icbhi_score, acc

def train_ce_1(model, train_loader, val_loader, train_transform, val_transform, criterion, optimizer, epochs, scheduler, n_classes, K=1):

    train_losses = []; val_losses = []; train_se_scores = []; train_sp_scores = []; train_icbhi_scores = []; train_acc_scores = []; val_se_scores = []; val_sp_scores = []; val_icbhi_scores = []; val_acc_scores = []

    best_val_acc = 0
    best_icbhi_score = 0
    best_se = 0
    best_sp = 0
    best_epoch_acc = 0
    best_epoch_icbhi = 0
    best_weight = None

    for i in range(1, epochs+1):
        
        print(f"Epoch {i}")

        train_loss, train_se, train_sp, train_icbhi_score, train_acc = train_epoch(model, train_loader, train_transform, criterion, optimizer, scheduler, n_classes, K)
        train_losses.append(train_loss); train_se_scores.append(train_se); train_sp_scores.append(train_sp); train_icbhi_scores.append(train_icbhi_score); train_acc_scores.append(train_acc)
        print(f"Train loss : {format(train_loss, '.4f')}\tTrain SE : {format(train_se, '.4f')}\tTrain SP : {format(train_sp, '.4f')}\tTrain Score : {format(train_icbhi_score, '.4f')}\tTrain Acc : {format(train_acc, '.4f')}")

        val_loss, val_se, val_sp, val_icbhi_score, val_acc = val_epoch(model, val_loader, val_transform, criterion, n_classes, K)
        val_losses.append(val_loss); val_se_scores.append(val_se); val_sp_scores.append(val_sp); val_icbhi_scores.append(val_icbhi_score); val_acc_scores.append(val_acc)
        print(f"Val loss : {format(val_loss, '.4f')}\tVal SE : {format(val_se, '.4f')}\tVal SP : {format(val_sp, '.4f')}\tVal Score : {format(val_icbhi_score, '.4f')}\tVal Acc : {format(val_acc, '.4f')}")          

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

        print(f"Val loss : {format(val_loss, '.4f')}\tVal SE : {format(val_se, '.4f')}\tVal SP : {format(val_sp, '.4f')}\tVal Score : {format(val_icbhi_score, '.4f')}\tVal Acc : {format(val_acc, '.4f')} best_icbhi_score so far: {format(best_icbhi_score, '.4f')}")

    report = f"best icbhi score is {format(best_icbhi_score, '.4f')} (se:{format(best_se, '.4f')} sp:{format(best_sp, '.4f')}) at epoch {best_epoch_icbhi}"
    print(report)

    return report, (best_sp, best_se, best_icbhi_score, best_weight), train_losses, val_losses, train_se_scores, train_sp_scores, train_icbhi_scores, train_acc_scores, val_se_scores, val_sp_scores, val_icbhi_scores, val_acc_scores
