from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import set_random_seed
import argparse
import torch
import os
from torch import nn
from torch.utils.data import DataLoader
import transformers
from torch.nn import MSELoss, BCEWithLogitsLoss, SmoothL1Loss
import numpy as np
import random
import csv
import tempfile
from src.data.featurizer import Vocab, N_ATOM_TYPES, N_BOND_TYPES
from src.data.finetune_dataset import MoleculeDataset
from src.data.collator import Collator_tune
from src.model.light import LiGhTPredictor as LiGhT
from src.trainer.finetune_trainer import Trainer, FLAG_Trainer, L2SP_Trainer
from src.trainer.evaluator import Evaluator
from src.trainer.result_tracker import Result_Tracker
from src.model_config import config_dict
import warnings
warnings.filterwarnings("ignore")

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description="Arguments for training LiGhT", allow_abbrev=False)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--n_threads", type=int, default=8)
    
    # Experiment settings
    parser.add_argument("--config", type=str, default='base')
    parser.add_argument("--model_path", type=str, help="Pretrained weights for fine-tuning.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--dataset_type", type=str, required=True, choices=["classification", 'regression'])
    parser.add_argument("--metric", type=str, required=True, choices=['rocauc', 'ap', 'acc', 'rmse', 'mae', 'r2', 'spearman', 'pearson', 'mcc'])
    parser.add_argument("--split", type=str, required=True)
    
    # Training hyperparameters
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--dropout", type=float, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no_norm_label", action='store_true')

    # Model hyperparameters
    parser.add_argument("--n_predictor_layers", type=int, default=2)
    parser.add_argument("--d_predictor_hidden", type=int, default=256)
    
    # Fine-tuning strategies
    # FLAG
    parser.add_argument("--use_flag", action='store_true')
    parser.add_argument("--flag_m", type=int, default=3, choices=[1,2,3,4])
    parser.add_argument("--flag_step_size", type=float, default=0.01, choices=[0.001, 0.003, 0.005, 0.01])
    # LLRD
    parser.add_argument("--use_llrd", action='store_true')
    parser.add_argument("--llrd_decay_coef", type=float, default=0.8, choices=[0.95, 0.9, 0.85, 0.8])
    # L2SP
    parser.add_argument("--use_l2sp", action='store_true')
    parser.add_argument("--l2sp_weight", type=float, default=0.0001, choices=[0.0001, 0.001, 0.01, 0.1])
    # ReInit
    parser.add_argument("--use_reinit", action='store_true')
    parser.add_argument("--reinit_n_layers", type=int, default=3, choices=[1,2,3,4])

    parser.add_argument("--output_dir", type=Path, help="Directory to save loss_history.csv during training.")
    parser.add_argument("--output_file", type=str, help="Optional CSV of held-out test SMILES and labels.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation_only", action="store_true", help="Train with the test split held back.")
    mode.add_argument("--evaluate_checkpoint", type=Path, help="Evaluate a saved fine-tuned checkpoint once.")
    parser.add_argument("--checkpoint_out", type=Path, help="Save the weights from the best validation epoch.")
    args = parser.parse_args()
    if args.evaluate_checkpoint is None and args.model_path is None:
        parser.error("--model_path is required for fine-tuning.")
    if args.evaluate_checkpoint is not None and (args.checkpoint_out or args.output_dir):
        parser.error("Output checkpoints and loss histories are available during training.")
    if args.validation_only and args.output_file:
        parser.error("--output_file requires test evaluation.")
    if args.n_epochs < 1:
        parser.error("--n_epochs must be positive.")
    return args

def init_params(module):
    """
    Initialize model parameters
    """
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02)
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)

def seed_worker(worker_id):
    """
    Set random seed
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_llrd_lr(model, init_lr, decay_coef):
    """
    Get LLRD learning rate
    """
    param_coef = {
        'predictor': init_lr * 1,
        'model.mol_T_layers.11.': init_lr * decay_coef,
        'model.mol_T_layers.10.': init_lr * (decay_coef ** 2),
        'model.mol_T_layers.9.': init_lr * (decay_coef ** 3),
        'model.mol_T_layers.8.': init_lr * (decay_coef ** 4),
        'model.mol_T_layers.7.': init_lr * (decay_coef ** 5),
        'model.mol_T_layers.6.': init_lr * (decay_coef ** 6),
        'model.mol_T_layers.5.': init_lr * (decay_coef ** 7),
        'model.mol_T_layers.4.': init_lr * (decay_coef ** 8),
        'model.mol_T_layers.3.': init_lr * (decay_coef ** 9),
        'model.mol_T_layers.2.': init_lr * (decay_coef ** 10),
        'model.mol_T_layers.1.': init_lr * (decay_coef ** 11),
        'model.mol_T_layers.0.': init_lr * (decay_coef ** 12),
    }
    layer_names = []
    for idx, (name, param) in enumerate(model.named_parameters()):
        layer_names.append(name)
    other = init_lr * (decay_coef ** 13)
    parameters = []
    for idx, (name, param) in enumerate(model.named_parameters()):
        lr = 0
        for key in param_coef.keys():
            if key in name:
                lr = param_coef[key]
                print(name, lr)
        if lr == 0:
            lr = other
        parameters += [{'params': [param], 'lr': lr}]
    return parameters

def get_predictor(d_input_feats, n_tasks, n_layers, predictor_drop, device, d_hidden_feats=None):
    """
    Get predictor
    """
    if n_layers == 1:
        predictor = nn.Linear(d_input_feats, n_tasks)
    else:
        predictor = nn.ModuleList()
        predictor.append(nn.Linear(d_input_feats, d_hidden_feats))
        predictor.append(nn.Dropout(predictor_drop))
        predictor.append(nn.GELU())
        for _ in range(n_layers - 2):
            predictor.append(nn.Linear(d_hidden_feats, d_hidden_feats))
            predictor.append(nn.Dropout(predictor_drop))
            predictor.append(nn.GELU())
        predictor.append(nn.Linear(d_hidden_feats, n_tasks))
        predictor = nn.Sequential(*predictor)
    predictor.apply(lambda module: init_params(module))
    return predictor.to(device)


def save_weights(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(path.parent), prefix="." + path.name, delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(model.state_dict(), handle)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def finetune(args):
    """
    Fine-tune model
    """
    set_random_seed(args.seed, n_threads=max(1, args.n_threads))
    config = config_dict[args.config]
    vocab = Vocab(N_ATOM_TYPES, N_BOND_TYPES)
    g = torch.Generator()
    g.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    collator = Collator_tune(config['path_length'])

    # Dataset loading
    train_dataset = MoleculeDataset(root_path=args.data_path, dataset=args.dataset, dataset_type=args.dataset_type, split_name=f'{args.split}', split='train')
    def loader(dataset, training=False):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=training, num_workers=args.n_threads,
                          worker_init_fn=seed_worker, generator=g, drop_last=training, collate_fn=collator)

    def test_loader():
        dataset = MoleculeDataset(root_path=args.data_path, dataset=args.dataset, dataset_type=args.dataset_type,
                                  split_name=args.split, split="test")
        if args.output_file:
            with open(args.output_file, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["smiles", "label"])
                for smiles, labels in zip(dataset.smiless, dataset.labels):
                    writer.writerow([smiles, ",".join(map(str, labels.tolist()))])
        return loader(dataset)

    # Model loading
    model = LiGhT(
        d_node_feats=config['d_node_feats'],
        d_edge_feats=config['d_edge_feats'],
        d_g_feats=config['d_g_feats'],
        d_fp_feats=train_dataset.d_fps,
        d_md_feats=train_dataset.d_mds,
        d_hpath_ratio=config['d_hpath_ratio'],
        n_mol_layers=config['n_mol_layers'],
        path_length=config['path_length'],
        n_heads=config['n_heads'],
        n_ffn_dense_layers=config['n_ffn_dense_layers'],
        input_drop=0,
        attn_drop=args.dropout,
        feat_drop=args.dropout,
        n_node_types=vocab.vocab_size
    ).to(device)
    
    # Fine-tuning settings
    if args.evaluate_checkpoint is None:
        pretrained = torch.load(args.model_path, map_location="cpu")
        model.load_state_dict({key[7:] if key.startswith("module.") else key: value
                               for key, value in pretrained.items()})
    model.predictor = get_predictor(d_input_feats=config['d_g_feats'] * 3, n_tasks=train_dataset.n_tasks, n_layers=args.n_predictor_layers, predictor_drop=args.dropout, device=device, d_hidden_feats=args.d_predictor_hidden)
    del model.md_predictor
    del model.fp_predictor
    del model.node_predictor
    print("Total model parameters: {:.2f}M".format(sum(x.numel() for x in model.parameters()) / 1e6))

    if args.metric in ['spearman', 'pearson']:
        loss_fn = SmoothL1Loss(reduction='none')
    elif args.metric in ['mae', 'rmse']:
        loss_fn = MSELoss(reduction='none')
    else:
        loss_fn = BCEWithLogitsLoss(reduction='none')

    if args.dataset_type == 'regression' and (not args.no_norm_label):
        mean, std = train_dataset.mean.numpy(), train_dataset.std.numpy()
    else:
        mean, std = None, None

    if args.dataset_type == 'classification':
        evaluator = Evaluator(args.dataset, args.metric, train_dataset.n_tasks)
    else:
        evaluator = Evaluator(args.dataset, args.metric, train_dataset.n_tasks, mean=mean, std=std)

    result_tracker = Result_Tracker(args.metric)
    summary_writer = None

    if args.evaluate_checkpoint is not None:
        model.load_state_dict(torch.load(str(args.evaluate_checkpoint), map_location="cpu"))
        trainer = Trainer(args, None, None, loss_fn, evaluator, result_tracker, summary_writer, device=device,
                          label_mean=torch.from_numpy(mean).to(device) if mean is not None else None,
                          label_std=torch.from_numpy(std).to(device) if std is not None else None)
        score, _ = trainer.eval(model, test_loader())
        print("Test: {:.17g}".format(float(np.mean(score))))
        return

    val_dataset = MoleculeDataset(root_path=args.data_path, dataset=args.dataset, dataset_type=args.dataset_type,
                                  split_name=args.split, split="val")
    train_loader, val_loader = loader(train_dataset, training=True), loader(val_dataset)
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Empty training or validation loader. Check the split and batch size.")

    optimizer = transformers.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = transformers.get_polynomial_decay_schedule_with_warmup(optimizer, args.n_epochs * len(train_dataset) // args.batch_size // 5, args.n_epochs * len(train_dataset) // args.batch_size, 1e-9)

    # Fine-tuning
    if args.use_flag:
        trainer = FLAG_Trainer(args, config['d_g_feats'], optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device=device, label_mean=torch.from_numpy(mean).to(device) if mean is not None else None, label_std=torch.from_numpy(std).to(device) if std is not None else None)
    elif args.use_llrd:
        parameters = get_llrd_lr(model, args.lr, args.llrd_decay_coef)
        optimizer = transformers.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
        lr_scheduler = transformers.get_polynomial_decay_schedule_with_warmup(optimizer, args.n_epochs * len(train_dataset) // args.batch_size // 10, args.n_epochs * len(train_dataset) // args.batch_size, 1e-9)
        trainer = Trainer(args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device=device, label_mean=torch.from_numpy(mean).to(device) if mean is not None else None, label_std=torch.from_numpy(std).to(device) if std is not None else None)
    elif args.use_l2sp:
        trainer = L2SP_Trainer(args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device=device, label_mean=torch.from_numpy(mean).to(device) if mean is not None else None, label_std=torch.from_numpy(std).to(device) if std is not None else None)
    elif args.use_reinit:
        n_mol_layers = len(model.model.mol_T_layers)
        for layer_idx in range(n_mol_layers - args.reinit_n_layers, n_mol_layers):
            model.model.mol_T_layers[layer_idx].apply(init_params)
        trainer = Trainer(args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device=device, label_mean=torch.from_numpy(mean).to(device) if mean is not None else None, label_std=torch.from_numpy(std).to(device) if std is not None else None)
    else:
        trainer = Trainer(args, optimizer, lr_scheduler, loss_fn, evaluator, result_tracker, summary_writer, device=device, label_mean=torch.from_numpy(mean).to(device) if mean is not None else None, label_std=torch.from_numpy(std).to(device) if std is not None else None)

    best_train, best_val = trainer.fit_validation(model, train_loader, val_loader)
    if args.checkpoint_out:
        save_weights(model, args.checkpoint_out)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "loss_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_loss", "valid_loss"])
            for epoch, (train_loss, valid_loss) in enumerate(
                    zip(trainer.train_loss_history, trainer.val_loss_history), start=1):
                writer.writerow([epoch, train_loss, valid_loss])
    if args.validation_only:
        print("Validation: {:.17g}".format(best_val))
    else:
        test, _ = trainer.eval(model, test_loader())
        print("Training: {:.3f}, Validation: {:.3f}, Test: {:.3f}".format(best_train, best_val, float(np.mean(test))))
            
if __name__ == '__main__':
    args = parse_args()
    finetune(args)
