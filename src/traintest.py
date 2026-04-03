import sys
import os
import datetime
sys.path.append(os.path.dirname(os.path.dirname(sys.path[0])))
from utilities import *
import time
import torch
from torch import nn
import numpy as np
import pickle
from torch.cuda.amp import autocast,GradScaler
#import wandb
from util.misc import adjust_learning_rate, warmup_learning_rate, set_optimizer, update_moving_average
from util.misc import AverageMeter, accuracy, save_model, update_json
from icbhi_util import get_score
from copy import deepcopy

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# labels=['Normal','Crackle','Wheeze','both']
# confusion=ConfusionMatrix(num_classs=4,labels=labels)
def train(audio_model, train_loader, test_loader, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('running on ' + str(device))
    torch.set_grad_enabled(True)

    # Initialize all of the statistics we want to keep track of
    batch_time = AverageMeter()
    per_sample_time = AverageMeter()
    data_time = AverageMeter()
    per_sample_data_time = AverageMeter()
    loss_meter = AverageMeter()
    per_sample_dnn_time = AverageMeter()
    progress = []
    # best_cum_mAP is checkpoint ensemble from the first epoch to the best epoch
    best_epoch, best_cum_epoch, best_mAP, best_acc, best_cum_mAP = 0, 0, -np.inf, -np.inf, -np.inf
    best_icbhi_score = 0
    global_step, epoch = 0, 0
    start_time = time.time()
    exp_dir = '/home/respiration/SYF/ssast/src/exp/icbhi_model'

    def _save_progress():
        progress.append([epoch, global_step, best_epoch, best_mAP,
                time.time() - start_time])
        with open("%s/progress.pkl" % exp_dir, "wb") as f:
            pickle.dump(progress, f)

    if not isinstance(audio_model, nn.DataParallel):
        audio_model = nn.DataParallel(audio_model)
    #test1 = test1.to(device)
    audio_model = audio_model.to(device)
    # Set up the optimizer
    trainables = [p for p in audio_model.parameters() if p.requires_grad]
    print('Total parameter number is : {:.3f} million'.format(sum(p.numel() for p in audio_model.parameters()) / 1e6))
    print('Total trainable parameter number is : {:.3f} million'.format(sum(p.numel() for p in trainables) / 1e6))

    # diff lr optimizer
    mlp_list = ['mlp_head.0.weight', 'mlp_head.0.bias', 'mlp_head.1.weight', 'mlp_head.1.bias']
    mlp_params = list(filter(lambda kv: kv[0] in mlp_list, audio_model.module.named_parameters()))
    base_params = list(filter(lambda kv: kv[0] not in mlp_list, audio_model.module.named_parameters()))
    mlp_params = [i[1] for i in mlp_params]
    base_params = [i[1] for i in base_params]
    # only finetuning small/tiny models on balanced audioset uses different learning rate for mlp head
    print('The mlp header uses {:d} x larger lr'.format(args.head_lr))
    optimizer = torch.optim.Adam([{'params': base_params, 'lr': args.lr}, {'params': mlp_params, 'lr': args.lr * args.head_lr}], weight_decay=5e-7, betas=(0.95, 0.999))
    mlp_lr = optimizer.param_groups[1]['lr']
    lr_list = [args.lr, mlp_lr]

    print('Total mlp parameter number is : {:.3f} million'.format(sum(p.numel() for p in mlp_params) / 1e6))
    print('Total base parameter number is : {:.3f} million'.format(sum(p.numel() for p in base_params) / 1e6))

    # # dataset specific settings
    # if args.dataset == 'audioset':
    #     if len(train_loader.dataset) > 2e5:
    #         print('scheduler for full audioset is used')
    #         scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [2,3,4,5], gamma=0.5, last_epoch=-1)
    #     else:
    #         print('scheduler for balanced audioset is used')
    #         scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [10, 15, 20, 25], gamma=0.5, last_epoch=-1)
    #     main_metrics = 'mAP'
    #     loss_fn = nn.BCEWithLogitsLoss()
    #     warmup = True
    # elif args.dataset == 'esc50':
    #     print('scheduler for esc-50 is used')
    #     scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, list(range(5,26)), gamma=0.85)
    #     main_metrics = 'acc'
    #     loss_fn = nn.CrossEntropyLoss()
    #     warmup = False
    # elif args.dataset == 'speechcommands':
    #     print('scheduler for speech commands is used')
    #     scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, list(range(5,26)), gamma=0.85)
    #     main_metrics = 'acc'
    #     loss_fn = nn.BCEWithLogitsLoss()
    #     warmup = False
    # else:
    #     raise ValueError('unknown dataset, dataset should be in [audioset, speechcommands, esc50]')
    # print('now training with {:s}, main metrics: {:s}, loss function: {:s}, learning rate scheduler: {:s}'.format(str(args.dataset), str(main_metrics), str(loss_fn), str(scheduler)))

    if args.adaptschedule == True:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=args.lr_patience, verbose=True)
        print('now use adaptive learning rate scheduler.')
    else:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, list(range(args.lrscheduler_start, 1000, args.lrscheduler_step)),gamma=args.lrscheduler_decay)
    main_metrics = args.metrics
    if args.loss == 'BCE':
        loss_fn = nn.BCEWithLogitsLoss()
    elif args.loss == 'CE':
        loss_fn = nn.CrossEntropyLoss()
    args.loss_fn = loss_fn

    print('now training with {:s}, main metrics: {:s}, loss function: {:s}, learning rate scheduler: {:s}'.format(str(args.dataset), str(main_metrics), str(loss_fn), str(scheduler)))
    print('The learning rate scheduler starts at {:d} epoch with decay rate of {:.3f} every {:d} epoches'.format(args.lrscheduler_start, args.lrscheduler_decay, args.lrscheduler_step))

    epoch += 1

    print("current #steps=%s, #epochs=%s" % (global_step, epoch))
    print("start training...")
    result = np.zeros([args.n_epochs, 10])
    audio_model.train()
    #test1.train()
    for param in audio_model.parameters():
        param.requires_grad_(True)
    # for param in test1.parameters():
    #     param.requires_grad_(True)
    while epoch < args.n_epochs + 1:
        begin_time = time.time()
        end_time = time.time()
        audio_model.train()
        print('---------------')
        print(datetime.datetime.now())
        print("current #epochs=%s, #steps=%s" % (epoch, global_step))

        for i, (audio_input, labels) in enumerate(train_loader):

            B = audio_input.size(0)
            audio_input = audio_input.reshape(B,1024,128).to(device)
            audio_input = audio_input.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            data_time.update(time.time() - end_time)
            per_sample_data_time.update((time.time() - end_time) / audio_input.shape[0])
            dnn_start_time = time.time()

            # first several steps for warm-up
            if global_step <= 1000 and global_step % 50 == 0 and args.warmup == True:
                for group_id, param_group in enumerate(optimizer.param_groups):
                    warm_lr = (global_step / 1000) * lr_list[group_id]
                    param_group['lr'] = warm_lr
                    print('warm-up learning rate is {:f}'.format(param_group['lr']))
            #audio_input = test1(audio_input)
            audio_output = audio_model(audio_input, args.task)
            if isinstance(loss_fn, torch.nn.CrossEntropyLoss):
            #     loss = loss_fn(audio_output, torch.argmax(labels.long(), axis=1))
                # test = torch.argmax(audio_output.float(), axis=1) #[batch]
                # test = test.float()
                # labels = labels.float()
                # #loss = loss_fn(audio_output, torch.argmax(labels.long(), axis=1))

                # loss = loss_fn(test, labels)
                                # 确保标签是long类型且不需要梯度
                labels = labels.long()  # CrossEntropyLoss需要long类型标签
                # 直接使用原始logits计算损失（无需argmax或float转换）
                loss = loss_fn(audio_output, labels)
            else:
                loss = loss_fn(audio_output, labels)


            optimizer.zero_grad()
            loss.backward()
            total_grad = 0
            for name, param in audio_model.named_parameters():
                if param.grad is not None:
                    total_grad += param.grad.abs().sum().item()


            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(audio_model.parameters(), max_norm=1.0)
            optimizer.step()

            # record loss
            loss_meter.update(loss.item(), B)
            batch_time.update(time.time() - end_time)
            per_sample_time.update((time.time() - end_time)/audio_input.shape[0])
            per_sample_dnn_time.update((time.time() - dnn_start_time)/audio_input.shape[0])

            print_step = global_step % args.n_print_steps == 0
            early_print_step = epoch == 0 and global_step % (args.n_print_steps/10) == 0
            print_step = print_step or early_print_step

            if print_step and global_step != 0:
                print('Epoch: [{0}][{1}/{2}]\t'
                  'Per Sample Total Time {per_sample_time.avg:.5f}\t'
                  'Per Sample Data Time {per_sample_data_time.avg:.5f}\t'
                  'Per Sample DNN Time {per_sample_dnn_time.avg:.5f}\t'
                  'Train Loss {loss_meter.avg:.4f}\t'.format(
                   epoch, i, len(train_loader), per_sample_time=per_sample_time, per_sample_data_time=per_sample_data_time,
                      per_sample_dnn_time=per_sample_dnn_time, loss_meter=loss_meter), flush=True)
                if np.isnan(loss_meter.avg):
                    print("yuan training diverged...")
                    torch.save(audio_model.state_dict(), "%s/models/nan_audio_model.pth" % (exp_dir))
                    torch.save(optimizer.state_dict(), "%s/models/nan_optim_state.pth" % (exp_dir))
                    with open(exp_dir + '/audio_input.npy', 'wb') as f:
                        np.save(f, audio_input.cpu().detach().numpy())
                    np.savetxt(exp_dir + '/audio_output.csv', audio_output.cpu().detach().numpy(), delimiter=',')
                    np.savetxt(exp_dir + '/labels.csv', labels.cpu().detach().numpy(), delimiter=',')
                    print('audio output and label saved for debugging.')
                    #return
                # if args.use_wandb:
                #     wandb.log({
                #         "Epoch": epoch,
                #         "Train Loss": loss_meter.avg,
                #         "Per Sample Total Time": per_sample_time.avg,
                #         "Per Sample Data Time": per_sample_data_time.avg,
                #         "Per Sample DNN Time": per_sample_dnn_time.avg,
                #         "Learning Rate": optimizer.param_groups[0]['lr'],
                #         "Step": global_step
                #     })

            end_time = time.time()
            global_step += 1
        
        print('start validation')
        #stats, valid_loss = validate(audio_model, test_loader, args, epoch )
        ##测试

        se,sp,icbhi_score, valid_loss = validate( audio_model, test_loader, args, epoch)

        print('eepoch:',epoch,'se:', se, 'sp:', sp, 'icbhi_score:', icbhi_score)
        print("se: {:.6f}".format(se))
        print("sp: {:.6f}".format(sp))
        print("icbhi_score: {:.6f}".format(icbhi_score))
        print("train_loss: {:.6f}".format(loss_meter.avg))
        print("valid_loss: {:.6f}".format(valid_loss))
        print('validation finished')
        loss_meter.reset()

        scheduler.step()


    
        # ensemble results
        # cum_stats = validate_ensemble(args, epoch)
        # cum_mAP = np.mean([stat['AP'] for stat in cum_stats])
        # cum_mAUC = np.mean([stat['auc'] for stat in cum_stats])
        # cum_acc = cum_stats[0]['acc']

        # mAP = np.mean([stat['AP'] for stat in stats])
        # mAUC = np.mean([stat['auc'] for stat in stats])
        # acc = stats[0]['acc']

        # middle_ps = [stat['precisions'][int(len(stat['precisions'])/2)] for stat in stats]
        # middle_rs = [stat['recalls'][int(len(stat['recalls'])/2)] for stat in stats]
        # average_precision = np.mean(middle_ps)
        # average_recall = np.mean(middle_rs)

        # if main_metrics == 'mAP':
        #     print("mAP: {:.6f}".format(mAP))
        # else:
        #     print("acc: {:.6f}".format(acc))
        # print("AUC: {:.6f}".format(mAUC))
        # print("Avg Precision: {:.6f}".format(average_precision))
        # print("Avg Recall: {:.6f}".format(average_recall))
        # print("d_prime: {:.6f}".format(d_prime(mAUC)))
        # print("train_loss: {:.6f}".format(loss_meter.avg))
        # print("valid_loss: {:.6f}".format(valid_loss))
        
        # if args.use_wandb:
        #     # Assuming stats is a dictionary with all your validation metrics
        #     wandb.log({
        #         "Epoch": epoch,
        #         "Validation Loss": valid_loss,
        #         "Validation mAP": mAP,
        #         "Validation Accuracy": acc,  # Adjust according to your stats dictionary
        #         "Validation AUC": mAUC
        #     })

        
        # if main_metrics == 'mAP':
        #     result[epoch-1, :] = [mAP, mAUC, average_precision, average_recall, d_prime(mAUC), loss_meter.avg, valid_loss, cum_mAP, cum_mAUC, optimizer.param_groups[0]['lr']]
        # else:
        #     result[epoch-1, :] = [acc, mAUC, average_precision, average_recall, d_prime(mAUC), loss_meter.avg, valid_loss, cum_acc, cum_mAUC, optimizer.param_groups[0]['lr']]
        # np.savetxt(exp_dir + '/result.csv', result, delimiter=',')
        # print('validation finished')

        if icbhi_score > best_icbhi_score:
            best_mAP = icbhi_score
            # if main_metrics == 'mAP':
            best_epoch = epoch

        # if acc > best_acc:
        #     best_acc = acc
        #     if main_metrics == 'acc':
        #         best_epoch = epoch

        # if cum_mAP > best_cum_mAP:
        #     best_cum_epoch = epoch
        #     best_cum_mAP = cum_mAP

        if best_epoch == epoch:
            torch.save(audio_model.state_dict(), "%s/best_audio_model.pth" % (exp_dir))
            torch.save(optimizer.state_dict(), "%s/best_optim_state.pth" % (exp_dir))

        # save every models
        #torch.save(audio_model.state_dict(), "%s/models/audio_model.%d.pth" % (exp_dir, epoch))
        #if len(train_loader.dataset) > 2e5:
        #    torch.save(optimizer.state_dict(), "%s/models/optim_state.%d.pth" % (exp_dir, epoch))

        # if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        #     print('adaptive learning rate scheduler step')
        #     scheduler.step(mAP)
        # else:
        print('normal learning rate scheduler step')
        scheduler.step()

        print('Epoch-{0} lr: {1}'.format(epoch, optimizer.param_groups[0]['lr']))
        print('Epoch-{0} lr: {1}'.format(epoch, optimizer.param_groups[1]['lr']))

        # with open(exp_dir + '/stats_' + str(epoch) +'.pickle', 'wb') as handle:
        #     pickle.dump(stats, handle, protocol=pickle.HIGHEST_PROTOCOL)
        # _save_progress()

        finish_time = time.time()
        print('epoch {:d} training time: {:.3f}'.format(epoch, finish_time-begin_time))

        epoch += 1

        # break if lr too small
        # if optimizer.param_groups[0]['lr'] < args.lr/64 and epoch > 10:
        #     break

        batch_time.reset()
        per_sample_time.reset()
        data_time.reset()
        per_sample_data_time.reset()
        loss_meter.reset()
        per_sample_dnn_time.reset()

    # if args.wa == True:
    #     stats = validate_wa(audio_model, test_loader, args, args.wa_start, args.wa_end)
    #     mAP = np.mean([stat['AP'] for stat in stats])
    #     mAUC = np.mean([stat['auc'] for stat in stats])
    #     middle_ps = [stat['precisions'][int(len(stat['precisions'])/2)] for stat in stats]
    #     middle_rs = [stat['recalls'][int(len(stat['recalls'])/2)] for stat in stats]
    #     average_precision = np.mean(middle_ps)
    #     average_recall = np.mean(middle_rs)
    #     wa_result = [mAP, mAUC, average_precision, average_recall, d_prime(mAUC)]
    #     print('---------------Training Finished---------------')
    #     print('weighted averaged models results')
    #     print("mAP: {:.6f}".format(mAP))
    #     print("AUC: {:.6f}".format(mAUC))
    #     print("Avg Precision: {:.6f}".format(average_precision))
    #     print("Avg Recall: {:.6f}".format(average_recall))
    #     print("d_prime: {:.6f}".format(d_prime(mAUC)))
    #     print("train_loss: {:.6f}".format(loss_meter.avg))
    #     print("valid_loss: {:.6f}".format(valid_loss))
    #     np.savetxt(exp_dir + '/wa_result.csv', wa_result)

# def validate(audio_model, val_loader, args, epoch):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     batch_time = AverageMeter()
#     if not isinstance(audio_model, nn.DataParallel):
#         audio_model = nn.DataParallel(audio_model)
#     audio_model = audio_model.to(device)
#     # switch to evaluate mode
#     audio_model.eval()

#     end = time.time()
#     A_predictions = []
#     A_targets = []
#     A_loss = []
#     with torch.no_grad():
#         for i, (audio_input, labels) in enumerate(val_loader):
#             B = audio_input.size(0)
#             audio_input = audio_input.to(device)
#             audio_input = audio_input.reshape(B,1024,128).to(device)
#             # compute output
#             audio_output = audio_model(audio_input, args.task)
#             audio_output = torch.sigmoid(audio_output)
#             predictions = audio_output.to('cpu').detach()

#             A_predictions.append(predictions)
#             A_targets.append(labels)

#             # compute the loss
#             labels = labels.to(device)
#             if isinstance(args.loss_fn, torch.nn.CrossEntropyLoss):
#                 loss = args.loss_fn(audio_output, torch.argmax(labels.long(), axis=1))
#             else:
#                 loss = args.loss_fn(audio_output, labels)
#             A_loss.append(loss.to('cpu').detach())
#             batch_time.update(time.time() - end)
#             end = time.time()

#         audio_output = torch.cat(A_predictions)
#         target = torch.cat(A_targets)
#         loss = np.mean(A_loss)
#         stats = calculate_stats(audio_output, target)

#         # save the prediction here
#         exp_dir = args.exp_dir
#         if os.path.exists(exp_dir+'/predictions') == False:
#             os.mkdir(exp_dir+'/predictions')
#             np.savetxt(exp_dir+'/predictions/target.csv', target, delimiter=',')
#         np.savetxt(exp_dir+'/predictions/predictions_' + str(epoch) + '.csv', audio_output, delimiter=',')

#     return stats, loss

def validate( audio_model, val_loader, args, epoch):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_time = AverageMeter()
    if not isinstance(audio_model, nn.DataParallel):
        audio_model = nn.DataParallel(audio_model)
    #test1 = test1.to(device)
    audio_model = audio_model.to(device)
    # switch to evaluate mode
    #test1.eval()
    audio_model.eval()
    TP = torch.zeros(4, dtype=torch.int64)
    GT = torch.zeros(4, dtype=torch.int64)
    end = time.time()
    A_predictions = []
    A_targets = []
    A_loss = []
    with torch.no_grad():
        for i, (audio_input,labels) in enumerate(val_loader):
            B = audio_input.size(0)
            audio_input = audio_input.to(device)
            #labels = labels.to(device)
            #audio_input = test1(audio_input)
            audio_input = audio_input.to(device)
            
            audio_input = audio_input.reshape(B,1024,128).to(device)
            #print('audio_input:',audio_input)
            # compute output
            audio_output = audio_model(audio_input, args.task)
            #audio_output = torch.sigmoid(audio_output)
            predictions = audio_output.to('cpu').detach()
            
            #打印
            # print(f"Batch {i + 1}/{len(val_loader)}:")
            
            # print("predictions:", predictions)
            #print('audio_output:',audio_output)

            A_predictions.append(predictions)
            A_targets.append(labels)
            args.loss_fn = torch.nn.CrossEntropyLoss()

            # compute the loss
            labels = labels.to(device)
            if isinstance(args.loss_fn, torch.nn.CrossEntropyLoss):
                test = torch.argmax(audio_output.float(), axis=1) #[batch]
                test = test.float()
                labels = labels.long()#labels = labels.float()
                loss = args.loss_fn(audio_output, labels)#loss = args.loss_fn(test, labels)
                #loss = args.loss_fn(audio_output, torch.argmax(labels.long(), axis=1))
            else:
                loss = args.loss_fn(audio_output, labels)
            A_loss.append(loss.to('cpu').detach())
            batch_time.update(time.time() - end)
            end = time.time()

        audio_output = torch.cat(A_predictions)
        target = torch.cat(A_targets)
        loss = np.mean(A_loss)
        #stats = calculate_stats(audio_output, target)
        labels_predicted = torch.argmax(audio_output, dim=1)

    assert len(labels_predicted) == len(target), \
        f"预测数({len(labels_predicted)})≠标签数({len(target)})"
    
    cm = confusion_matrix(labels_predicted, target)

        
    for idx in range(len(TP)):
        TP[idx] += torch.logical_and((labels_predicted==idx),(target==idx)).sum().item()
        GT[idx] += (target==idx).sum().item()

    # confusion.update(labels_predicted.to('cpu').numpy(), target.to('cpu').numpy())
    # confusion.save_both_matrices(path)
    se = sum(TP[1:])/sum(GT[1:])
    sp=TP[0]/GT[0]
    icbhi_score = (se+sp)/2.0

    print(f"Confusion Matrix:\n{cm}")
    print(f"SE: {se:.4f}, SP: {sp:.4f}, ICBHI Score: {icbhi_score:.4f}")
        

        # save the prediction here
        # exp_dir = args.exp_dir
        # if os.path.exists(exp_dir+'/predictions') == False:
        #     os.mkdir(exp_dir+'/predictions')
        #     np.savetxt(exp_dir+'/predictions/target.csv', target, delimiter=',')
        # np.savetxt(exp_dir+'/predictions/predictions_' + str(epoch) + '.csv', audio_output, delimiter=',')

    return se,sp,icbhi_score, loss


# def validate_ensemble(args, epoch):
#     exp_dir = args.exp_dir
#     target = np.loadtxt(exp_dir+'/predictions/target.csv', delimiter=',')
#     if epoch == 1:
#         cum_predictions = np.loadtxt(exp_dir + '/predictions/predictions_1.csv', delimiter=',')
#     else:
#         cum_predictions = np.loadtxt(exp_dir + '/predictions/cum_predictions.csv', delimiter=',') * (epoch - 1)        
#         predictions = np.loadtxt(exp_dir+'/predictions/predictions_' + str(epoch) + '.csv', delimiter=',')
#         cum_predictions = cum_predictions + predictions
#         # remove the prediction file to save storage space
#         os.remove(exp_dir+'/predictions/predictions_' + str(epoch-1) + '.csv')

#     cum_predictions = cum_predictions / epoch
#     np.savetxt(exp_dir+'/predictions/cum_predictions.csv', cum_predictions, delimiter=',')

#     stats = calculate_stats(cum_predictions, target)
#     return stats

# def save_predictions(exp_dir, epoch, predictions):
#     predictions_dir = os.path.join(exp_dir, 'predictions')
#     os.makedirs(predictions_dir, exist_ok=True)  # 确保目录存在
#     predictions_file = os.path.join(predictions_dir, f'predictions_{epoch}.csv')
#     print(f"Saving predictions to: {predictions_file}")
#     print(f"Predictions shape: {predictions.shape}")
#     np.savetxt(predictions_file, predictions, delimiter=',')

# def validate_ensemble(args, epoch):
#     exp_dir = args.exp_dir
#     predictions_dir = os.path.join(exp_dir, 'predictions')

#     # 加载目标标签
#     target_file = os.path.join(predictions_dir, 'target.csv')
#     if not os.path.exists(target_file):
#         raise FileNotFoundError(f"Target file not found: {target_file}")
#     target = np.loadtxt(target_file, delimiter=',')

#     # 初始化累积预测结果
#     if epoch == 1:
#         predictions_file = os.path.join(predictions_dir, 'predictions_1.csv')
#         if not os.path.exists(predictions_file):
#             raise FileNotFoundError(f"Predictions file not found for epoch 1: {predictions_file}")
#         cum_predictions = np.loadtxt(predictions_file, delimiter=',')
#     else:
#         cum_predictions_file = os.path.join(predictions_dir, 'cum_predictions.csv')
#         if not os.path.exists(cum_predictions_file):
#             raise FileNotFoundError(f"Cumulative predictions file not found: {cum_predictions_file}")
#         cum_predictions = np.loadtxt(cum_predictions_file, delimiter=',') * (epoch - 1)

#         predictions_file = os.path.join(predictions_dir, f'predictions_{epoch}.csv')
#         if not os.path.exists(predictions_file):
#             raise FileNotFoundError(f"Predictions file not found for epoch {epoch}: {predictions_file}")
#         predictions = np.loadtxt(predictions_file, delimiter=',')
#         cum_predictions = cum_predictions + predictions

#         # 删除上一个轮次的预测结果文件
#         previous_predictions_file = os.path.join(predictions_dir, f'predictions_{epoch-1}.csv')
#         if os.path.exists(previous_predictions_file):
#             os.rename(previous_predictions_file, os.path.join(predictions_dir, f'backup_predictions_{epoch-1}.csv'))

#     # 计算最终的累积预测结果
#     cum_predictions = cum_predictions / epoch

#     # 保存累积预测结果
#     np.savetxt(os.path.join(predictions_dir, 'cum_predictions.csv'), cum_predictions, delimiter=',')

#     # 计算统计指标
#     stats = calculate_stats(cum_predictions, target)

#     return stats



# def validate_wa(audio_model, val_loader, args, start_epoch, end_epoch):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     exp_dir = args.exp_dir

#     sdA = torch.load(exp_dir + '/models/audio_model.' + str(start_epoch) + '.pth', map_location=device)

#     model_cnt = 1
#     for epoch in range(start_epoch+1, end_epoch+1):
#         sdB = torch.load(exp_dir + '/models/audio_model.' + str(epoch) + '.pth', map_location=device)
#         for key in sdA:
#             sdA[key] = sdA[key] + sdB[key]
#         model_cnt += 1

#         # if choose not to save models of epoch, remove to save space
#         if args.save_model == False:
#             os.remove(exp_dir + '/models/audio_model.' + str(epoch) + '.pth')

#     # averaging
#     for key in sdA:
#         sdA[key] = sdA[key] / float(model_cnt)

#     audio_model.load_state_dict(sdA)

#     torch.save(audio_model.state_dict(), exp_dir + '/models/audio_model_wa.pth')

#     stats, loss = validate(audio_model, val_loader, args, 'wa')
#     return stats



