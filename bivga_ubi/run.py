"""Train, fine-tune or run a released BiVGA-Ubi model on paired lysine graphs."""

import argparse
import csv
import json
import math
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path

from .catalog import DEFAULT_MODELS, ROOT, checkpoint_threshold, get_model
from .sites import read_sites


_DIMS = {'esmc': 1152, 'esm23b': 2560, 'esmif': 512, 'mapdiff': 128, 'efmf': 640}
_TASKS = {
    'GAGV': ('sem', 'struc'), 'GAGVA': ('sem', 'struc'),
    'GA': ('sem',), 'GVA': ('struc',),
}


def load_library():
    tools = Path(os.environ.get('BIVGA_TOPIC_TOOLS', ROOT / 'Topic_tools')).resolve()
    if not (tools / 'PTM_Tools').is_dir() or not (tools / 'gvp').is_dir():
        raise FileNotFoundError(f'Cannot find PTM_Tools and gvp under {tools}')
    sys.path.insert(0, str(tools))
    import PTM_Tools.models as library
    return library


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_model(spec, library):
    config = {
        'sem_in_dim': _DIMS[spec.seq_feature], 'sem_hidden_dim': 512,
        'struc_in_dim': _DIMS[spec.str_feature], 'fused_dim': 256,
        'Cls_hidden_dim': 64, 'Cls_output_dim': 1,
    }
    return library.create_VGAE2Cls_model('VGAE2Cls_' + spec.family, config)


def load_weights(model, path):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if not isinstance(state, dict) or not state or any(not torch.is_tensor(value) for value in state.values()):
        raise ValueError(f'Expected a state_dict from the released model or this training CLI: {path}')
    if all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def collate(batch):
    import torch
    from torch_geometric.data import Batch

    seq, struct, labels = zip(*batch)
    return Batch.from_data_list(list(seq)), Batch.from_data_list(list(struct)), torch.tensor(
        [label if label is not None else float('nan') for label in labels], dtype=torch.float32,
    )


def loader(sites, args, spec, *, shuffle=False, batch_size=None):
    from torch.utils.data import DataLoader
    from .graphs import PairDataset

    for site in sites:
        source = site.structure_source.casefold()
        if source and source != spec.structure_source.casefold():
            raise ValueError(f'{site.site_id}: table uses {site.structure_source!r}, not {spec.structure_source!r}')
    data = PairDataset(sites, args.graph_dir, spec.seq_feature, spec.str_feature, spec.window, spec.basis)
    return DataLoader(data, batch_size=batch_size or args.batch_size or spec.batch_size, shuffle=shuffle, collate_fn=collate)


def forward_scores(model, batches, device, *, validation=False):
    import torch

    model.eval()
    output = []
    with torch.no_grad():
        for sequence, structure, _ in batches:
            inputs = sequence.to(device), structure.to(device)
            result = model(*inputs) if validation else model.inference(*inputs)
            logits = result['cls_logits'].detach().flatten().cpu()
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite output. Check embedding values, node alignment and structural distances.')
            output.append(logits)
    return torch.cat(output)


def scores(labels, predicted, probabilities):
    from sklearn.metrics import (accuracy_score, auc, f1_score, matthews_corrcoef, precision_recall_curve,
                                 precision_score, recall_score, roc_auc_score)

    result = {
        'Accuracy': accuracy_score(labels, predicted),
        'Precision_Macro': precision_score(labels, predicted, labels=[0, 1], average='macro', zero_division=0),
        'Recall_Macro': recall_score(labels, predicted, labels=[0, 1], average='macro', zero_division=0),
        'F1_Macro': f1_score(labels, predicted, labels=[0, 1], average='macro', zero_division=0),
        'MCC': matthews_corrcoef(labels, predicted),
    }
    if len(set(labels)) == 2:
        p, r, _ = precision_recall_curve(labels, probabilities)
        result['AUC'] = roc_auc_score(labels, probabilities)
        result['PR_AUC'] = auc(r, p)
    else:
        result['AUC'] = result['PR_AUC'] = None
    return {key: None if value is None else float(value) for key, value in result.items()}


def defaults(spec):
    atlas = spec.dataset == 'Atlas_Ubi'
    return {
        'epochs': 30, 'learning_rate': 1e-3 if atlas else 1e-4,
        'weight_decay': 1e-4 if atlas else 8e-3, 'lr_factor': 0.5 if atlas else 0.8,
        'balance': not atlas, 'batch_size': spec.batch_size,
    }


def train(args, spec, library, device):
    import torch

    train_sites, val_sites = read_sites(args.train_sites), read_sites(args.val_sites)
    for spl, name in ((train_sites, 'training'), (val_sites, 'validation')):
        labels = {site.label for site in spl}
        if labels != {0, 1}:
            raise ValueError(f'The {name} split must contain both known binary classes and no unlabeled sites')
    if {s.site_id for s in train_sites} & {s.site_id for s in val_sites}:
        raise ValueError('Training and validation share site IDs')
    if spec.dataset != 'Atlas_Ubi' and not args.allow_shared_proteins:
        if {s.entry for s in train_sites} & {s.entry for s in val_sites}:
            raise ValueError('Training and validation share proteins; verify protein-level split membership')
    if spec.finetune and not args.init_checkpoint:
        raise ValueError('A fine-tune run requires --init-checkpoint; the release does not establish every historical initializer')
    settings = defaults(spec)
    for field in settings:
        value = getattr(args, field)
        if value is not None:
            settings[field] = value
    if (settings['learning_rate'] <= 0 or settings['weight_decay'] < 0 or not 0 < settings['lr_factor'] < 1
            or not all(math.isfinite(settings[k]) for k in ('learning_rate', 'weight_decay', 'lr_factor'))):
        raise ValueError('Invalid optimization parameters')
    if settings['balance']:
        # The original zero-worker data loader samples negatives once and then shuffles them each epoch.
        positives = [s for s in train_sites if s.label == 1]
        negatives = [s for s in train_sites if s.label == 0]
        train_sites = positives + random.Random(args.seed).sample(negatives, min(len(positives), len(negatives)))
    train_batches = loader(train_sites, args, spec, shuffle=True, batch_size=settings['batch_size'])
    val_batches = loader(val_sites, args, spec, batch_size=settings['batch_size'])
    model = make_model(spec, library)
    if args.init_checkpoint:
        load_weights(model, args.init_checkpoint)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=settings['lr_factor'], patience=3)
    tasks = _TASKS[spec.family]
    balancer = library.DynamicMTLossBalancer(2 + 3 * len(tasks), queue_size=settings['epochs'] * len(train_batches), device=device)
    criterion = torch.nn.BCEWithLogitsLoss()
    output = args.output.resolve()
    for protected in (args.models_root.resolve(), (ROOT / 'Datasets').resolve()):
        if output.is_relative_to(protected):
            raise ValueError(f'Training cannot write into {protected}')
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(model=asdict(spec), train_sites=str(args.train_sites.resolve()), val_sites=str(args.val_sites.resolve()),
                    graph_dir=str(args.graph_dir.resolve()), seed=args.seed, device=str(device),
                    init_checkpoint=str(args.init_checkpoint.resolve()) if args.init_checkpoint else None,
                    training_examples=len(train_sites), validation_examples=len(val_sites),
                    accumulation_steps=args.accumulation_steps, early_stopping=args.patience, **settings)
    write_json(output / 'run.json', metadata)
    best, stale = -math.inf, 0
    val_labels = torch.tensor([s.label for s in val_sites], dtype=torch.float32)
    with (output / 'history_epoch_train.csv').open('x', newline='', encoding='utf-8') as history:
        writer = None
        for epoch in range(1, settings['epochs'] + 1):
            model.train()
            optimizer.zero_grad()
            total_loss = 0.0
            train_logits, train_labels = [], []
            for step, (seq, structure, labels) in enumerate(train_batches, 1):
                if ('struc' in tasks and not structure.edge_index.numel()) or ('sem' in tasks and not seq.edge_index.numel()):
                    raise ValueError('A reconstruction training batch has no edges in a required modality')
                seq, structure, labels = seq.to(device), structure.to(device), labels.to(device)
                res = model(seq, structure)
                logits = res['cls_logits'].flatten()
                aux = model.compute_loss(res)
                losses = [criterion(logits, labels), res['sparse_loss']]
                losses.extend(aux[f'{mod}_{kind}_loss'] for mod in tasks for kind in ('adj', 'recon', 'kl'))
                if not torch.isfinite(torch.stack(losses)).all():
                    raise ValueError(f'Nonfinite model loss at epoch {epoch}, batch {step}')
                loss = balancer.calc_mt_loss(losses)
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite balanced loss at epoch {epoch}, batch {step}; check the input graphs and loss terms')
                # Preserve the source gradient-accumulation scaling, including a final partial block.
                (loss / args.accumulation_steps).backward()
                if step % args.accumulation_steps == 0 or step == len(train_batches):
                    optimizer.step()
                    optimizer.zero_grad()
                total_loss += loss.detach().item()
                train_logits.append(logits.detach().cpu())
                train_labels.extend(labels.cpu().int().tolist())
            val_logits = forward_scores(model, val_batches, device, validation=True)
            threshold, val_pred, _ = library.find_optimal_threshold(val_logits, val_labels, metric='MCC')
            val = scores(val_labels.int().tolist(), val_pred.int().tolist(), val_logits.sigmoid().tolist())
            train_prob = torch.cat(train_logits).sigmoid()
            summary = scores(train_labels, (train_prob > threshold).int().tolist(), train_prob.tolist())
            scheduler.step(val['MCC'])
            row = {'Epoch': epoch, 'Epoch_train_loss': total_loss / len(train_batches),
                   **{f'Train_{k}': v for k, v in summary.items()},
                   **{f'Val_{k}': v for k, v in val.items()}, 'best_thr': threshold}
            if writer is None:
                writer = csv.DictWriter(history, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            history.flush()
            if args.save_all:
                torch.save(model.state_dict(), output / f'checkpoint{epoch}.pth')
            if val['MCC'] > best:
                best, stale = val['MCC'], 0
                torch.save(model.state_dict(), output / 'best.pth')
                write_json(output / 'best.json', {'model_id': spec.id, 'epoch': epoch, 'val_mcc': best, 'threshold': threshold})
            else:
                stale += 1
            print(f'epoch {epoch}: val MCC={val["MCC"]:.6f}, threshold={threshold:.2f}', flush=True)
            if stale >= args.patience:
                break
    print(output / 'best.pth')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def predict(args, spec, library, device):
    sites = read_sites(args.sites)
    checkpoint = args.checkpoint or (args.models_root / spec.checkpoint)
    threshold = args.threshold
    if threshold is None:
        metadata = checkpoint.with_suffix('.json')
        if checkpoint.name == 'best.pth' and metadata.is_file():
            settings = json.loads(metadata.read_text(encoding='utf-8'))
            if settings.get('model_id') != spec.id:
                raise ValueError('best.json is for a different model configuration')
            threshold = float(settings['threshold'])
        else:
            threshold = checkpoint_threshold(checkpoint)
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1')
    batches = loader(sites, args, spec, batch_size=args.batch_size or 64)
    model = make_model(spec, library)
    load_weights(model, checkpoint)
    model.to(device)
    output = args.output.resolve()
    if args.metrics and (args.metrics.resolve() == output or args.metrics.exists()):
        raise FileExistsError('The metrics destination must be a new file distinct from the predictions')
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = [site.label for site in sites]
    labeled = [i for i, outcome in enumerate(labels) if outcome is not None]
    result = []
    with output.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Entry_position', 'Entry', 'Position', 'Label', 'Probability', 'Prediction', 'Threshold', 'Repeat', 'Seed', 'Task'])
        for repetition in range(args.repeats):
            seed = (args.seed + repetition) % 2**32
            seed_everything(seed)
            probs = forward_scores(model, batches, device).sigmoid().tolist()
            # The historical test routine used a strict comparison with the validation threshold.
            prediction = [int(p > threshold) for p in probs]
            writer.writerows((s.site_id, s.entry, s.position, s.label, probability, pred, threshold,
                              repetition + 1, seed, spec.label_column)
                             for s, probability, pred in zip(sites, probs, prediction))
            if args.metrics and labeled:
                result.append({'Repeat': repetition + 1, 'Seed': seed, 'Labeled_sites': len(labeled),
                               **scores([labels[i] for i in labeled], [prediction[i] for i in labeled], [probs[i] for i in labeled])})
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        with args.metrics.open('x', encoding='utf-8') as handle:
            json.dump({'model_id': spec.id, 'threshold': threshold, 'by_repeat': result}, handle, indent=2, allow_nan=False)
            handle.write('\n')
    print(f'{output}: {len(sites)} sites × {args.repeats} runs; threshold={threshold}')


def positive(value):
    v = int(value)
    if v < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return v


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train_args, pred_args = commands.add_parser('train'), commands.add_parser('predict')
    for cmd in (train_args, pred_args):
        cmd.add_argument('--model', required=True, help='ID from python -m bivga_ubi.catalog list')
        cmd.add_argument('--models-root', type=Path, default=DEFAULT_MODELS)
        cmd.add_argument('--graph-dir', type=Path, required=True)
        cmd.add_argument('--output', type=Path, required=True, help='New run directory (train) or CSV file (predict)')
        cmd.add_argument('--device', default='auto')
        cmd.add_argument('--seed', type=int, default=0)
        cmd.add_argument('--batch-size', type=positive)
        cmd.add_argument('--threads', type=positive, help='Optional number of CPU threads used by Torch')
    for name in ('train-sites', 'val-sites'):
        train_args.add_argument('--' + name, type=Path, required=True)
    train_args.add_argument('--init-checkpoint', type=Path, help='Required for a fine-tune model ID')
    train_args.add_argument('--epochs', type=positive)
    train_args.add_argument('--learning-rate', type=float)
    train_args.add_argument('--weight-decay', type=float)
    train_args.add_argument('--lr-factor', type=float)
    train_args.add_argument('--balance', action=argparse.BooleanOptionalAction)
    train_args.add_argument('--patience', type=positive, default=5)
    train_args.add_argument('--accumulation-steps', type=positive, default=1)
    train_args.add_argument('--save-all', action='store_true')
    train_args.add_argument('--allow-shared-proteins', action='store_true', help='Only for intentional site-level splits')
    pred_args.add_argument('--sites', type=Path, required=True)
    pred_args.add_argument('--checkpoint', type=Path, help='Override the released checkpoint path')
    pred_args.add_argument('--threshold', type=float, help='Override the corresponding validation threshold')
    pred_args.add_argument('--repeats', type=positive, default=1)
    pred_args.add_argument('--metrics', type=Path, help='Optional JSON metrics per repeat (only labeled sites)')
    args = parser.parse_args(argv)
    try:
        if not 0 <= args.seed < 2**32:
            raise ValueError('Seed must be an unsigned 32-bit integer')
        spec = get_model(args.model)
        import torch
        library = load_library()
        torch.autograd.set_detect_anomaly(False)
        if args.threads:
            torch.set_num_threads(args.threads)
        device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable; specify --device cpu or install a matching CUDA build')
        seed_everything(args.seed)
        (train if args.command == 'train' else predict)(args, spec, library, device)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
