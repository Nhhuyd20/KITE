import torch
from torch import nn
import numpy as np
import os
from copy import deepcopy
from functools import partial
class Trainer():
    def __init__(self, args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device, label_mean=None, label_std=None, ddp=False, local_rank=0):
        self.args = args
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loss_fn = loss_fn
        self.evaluator = evaluator
        self.result_tracker = result_tracker
        self.summary_writer = summary_writer
        self.device = device
        self.label_mean = label_mean
        self.label_std = label_std
        self.ddp = ddp
        self.local_rank = local_rank
        self.train_loss_history = []
        self.val_loss_history = []
    
    
            
    def _forward_epoch(self, model, batched_data, perturb=None):
        (smiles, g, ecfp, md, labels) = batched_data
        ecfp = ecfp.to(self.device)
        md = md.to(self.device)
        g = g.to(self.device)
        labels = labels.to(self.device)
        predictions = model.forward_tune(g, ecfp, md, perturb)
        return predictions, labels

    def train_epoch(self, model, train_loader, epoch_idx):
        model.train()
        total_epoch_loss = 0.0
        num_batches = len(train_loader)
        for batch_idx, batched_data in enumerate(train_loader):
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad()
            predictions, labels = self._forward_epoch(model, batched_data)
            is_labeled = (~torch.isnan(labels)).to(torch.float32)
            labels = torch.nan_to_num(labels)
            if (self.label_mean is not None) and (self.label_std is not None):
                labels = (labels - self.label_mean)/self.label_std
            loss = (self.loss_fn(predictions, labels) * is_labeled).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            self.optimizer.step()
            total_epoch_loss += loss.item()
            if self.summary_writer is not None:
                self.summary_writer.add_scalar('Loss/train', loss, (epoch_idx-1)*len(train_loader)+batch_idx+1)
        avg_epoch_loss = total_epoch_loss/num_batches
        return avg_epoch_loss
    
    def fit(self, model, train_loader, val_loader, test_loader):
        best_train, best_val = self.fit_validation(model, train_loader, val_loader)
        best_test, _ = self.eval(model, test_loader)
        return best_train, best_val, float(np.mean(best_test))

    def fit_validation(self, model, train_loader, val_loader, train_epoch=None):
        """Train and restore the best epoch using only training and validation data."""
        train_epoch = self.train_epoch if train_epoch is None else train_epoch
        best_state = None
        best_train = best_val = None
        best_epoch = 0
        self.train_loss_history.clear()
        self.val_loss_history.clear()
        for epoch in range(1, self.args.n_epochs+1):
            if self.ddp:
                train_loader.sampler.set_epoch(epoch)
            avg_train_loss = train_epoch(model, train_loader, epoch)
            should_stop = False
            if self.local_rank == 0:
                self.train_loss_history.append(avg_train_loss)
                val_result, avg_val_loss = self.eval(model, val_loader)
                train_result, _ = self.eval(model, train_loader)
                self.val_loss_history.append(avg_val_loss)
                val = float(np.mean(val_result))
                if np.isfinite(val) and (best_val is None or self.result_tracker.update(best_val, val)):
                    best_val = val
                    best_train = float(np.mean(train_result))
                    best_epoch = epoch
                    best_state = {key: value.detach().to(device="cpu", copy=True)
                                  for key, value in model.state_dict().items()}
                print("Epoch {}: validation={:.6g}, train loss={:.6g}, validation loss={:.6g}".format(
                    epoch, val, avg_train_loss, avg_val_loss))
                should_stop = epoch - best_epoch >= 20
            if self.ddp:
                status = torch.tensor(int(should_stop), device=self.device)
                torch.distributed.broadcast(status, src=0)
                should_stop = bool(status.item())
            if should_stop:
                break
        if self.ddp:
            # All ranks restore the checkpoint that rank zero selected.
            for key, value in model.state_dict().items():
                if self.local_rank == 0 and best_state is not None:
                    value.copy_(best_state[key])
                torch.distributed.broadcast(value, src=0)
            scores = torch.tensor([best_train, best_val] if best_state is not None else [float("nan")] * 2,
                                  dtype=torch.float64, device=self.device)
            torch.distributed.broadcast(scores, src=0)
            best_train, best_val = scores.tolist()
        elif best_state is not None:
            model.load_state_dict(best_state)
        if best_val is None or not np.isfinite(best_val):
            raise ValueError("Validation did not produce a finite score.")
        return best_train, best_val

    @torch.no_grad()
    def eval(self, model, dataloader):
        model.eval()
        predictions_all = []
        labels_all = []
        total_eval_loss = 0.0
        num_batches = len(dataloader)
        for batched_data in dataloader:
            predictions, labels = self._forward_epoch(model, batched_data)
            is_labeled = (~torch.isnan(labels)).to(torch.float32)
            eval_labels = torch.nan_to_num(labels.clone())
            if (self.label_mean is not None) and (self.label_std is not None):
                eval_labels = (eval_labels - self.label_mean)/self.label_std
            loss = (self.loss_fn(predictions, eval_labels) * is_labeled).mean()
            total_eval_loss += loss.item()    
            predictions_all.append(predictions.detach().cpu())
            labels_all.append(labels.detach().cpu())
        result = self.evaluator.eval(torch.cat(labels_all), torch.cat(predictions_all))
        avg_eval_loss = total_eval_loss/num_batches
        return result, avg_eval_loss


class FLAG_Trainer(Trainer):
    def __init__(self, args, d_node_hidden, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device, label_mean=None, label_std=None, ddp=False, local_rank=0):
        super().__init__(args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device, label_mean=label_mean, label_std=label_std, ddp=ddp, local_rank=local_rank)
        self.d_node_hidden = d_node_hidden
    
    def train_epoch(self, model, train_loader, epoch_idx):
        model.train()
        total_epoch_loss = 0.0
        num_batches = len(train_loader)
        for batch_idx, batched_data in enumerate(train_loader):
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad()
            perturb_shape = (batched_data[1].number_of_nodes(), self.d_node_hidden)
            perturb = torch.FloatTensor(
                *perturb_shape).uniform_(-self.args.flag_step_size, self.args.flag_step_size).to(self.device)
            perturb.requires_grad_()
            predictions, labels = self._forward_epoch(model, batched_data, perturb)
            
            is_labeled = (~torch.isnan(labels)).to(torch.float32)
            labels = torch.nan_to_num(labels)
            if (self.label_mean is not None) and (self.label_std is not None):
                labels = (labels - self.label_mean)/self.label_std
            loss = (self.loss_fn(predictions, labels) * is_labeled).mean()
            loss /= self.args.flag_m
            for _ in range(self.args.flag_m - 1):
                loss.backward()
                perturb_data = perturb.detach() + self.args.flag_step_size * torch.sign(perturb.grad.detach())
                perturb.data = perturb_data.data
                perturb.grad[:] = 0
                predictions, labels = self._forward_epoch(model, batched_data, perturb)
                is_labeled = (~torch.isnan(labels)).to(torch.float32)
                labels = torch.nan_to_num(labels)
                if (self.label_mean is not None) and (self.label_std is not None):
                    labels = (labels - self.label_mean)/self.label_std
                loss = (self.loss_fn(predictions, labels) * is_labeled).mean()
                loss /= self.args.flag_m
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            self.optimizer.step()
            total_epoch_loss += loss.item()
            if self.summary_writer is not None:
                self.summary_writer.add_scalar('Loss/train', loss, (epoch_idx-1)*len(train_loader)+batch_idx+1)
        avg_epoch_loss = total_epoch_loss/num_batches
        return avg_epoch_loss

class SPRegularization(nn.Module):
    def __init__(self, source_model: nn.Module, target_model: nn.Module):
        super(SPRegularization, self).__init__()
        self.target_model = target_model
        self.source_weight = {}
        for name, param in source_model.named_parameters():
            if 'predictor' not in name:
                self.source_weight[name] = param.detach()
            else:
                pass

    def forward(self):
        output = 0.0
        for name, param in self.target_model.named_parameters():
            if name in self.source_weight.keys():
                output += 0.5 * torch.norm(param - self.source_weight[name]) ** 2
        return output

class L2SP_Trainer(Trainer):
    def __init__(self, args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device, label_mean=None, label_std=None, ddp=False, local_rank=0):
        super().__init__(args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device, label_mean=label_mean, label_std=label_std, ddp=ddp, local_rank=local_rank)
        self.args = args
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loss_fn = loss_fn
        self.evaluator = evaluator
        self.result_tracker = result_tracker
        self.summary_writer = summary_writer
        self.device = device
        self.label_mean = label_mean
        self.label_std = label_std
        self.ddp = ddp
        self.local_rank = local_rank

    def train_epoch(self, spr, model, train_loader, epoch_idx):
        model.train()
        total_epoch_loss = 0.0
        for batch_idx, batched_data in enumerate(train_loader):
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad()
            predictions, labels = self._forward_epoch(model, batched_data)
            is_labeled = (~torch.isnan(labels)).to(torch.float32)
            labels = torch.nan_to_num(labels)
            if (self.label_mean is not None) and (self.label_std is not None):
                labels = (labels - self.label_mean)/self.label_std
            loss = (self.loss_fn(predictions, labels) * is_labeled).mean() + self.args.l2sp_weight*spr()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            self.optimizer.step()
            total_epoch_loss += loss.item()
            if self.summary_writer is not None:
                self.summary_writer.add_scalar('Loss/train', loss, (epoch_idx-1)*len(train_loader)+batch_idx+1)
        return total_epoch_loss / len(train_loader)

    def fit_validation(self, model, train_loader, val_loader):
        source_model = deepcopy(model).to(self.device)
        train_epoch = partial(self.train_epoch, SPRegularization(source_model, model))
        return super().fit_validation(model, train_loader, val_loader, train_epoch=train_epoch)
