"""E3 Fashion-MNIST train/validation with epoch-boundary resume. Never reads test."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import FashionMNIST
from models import VARIANTS, build_model

EXPECTED_SPLIT = 'fb9fbd556d6e05d04035db8851b5ebf1c0441424cf953e624dac0a13a706514a'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def atomic_pt(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class Images(Dataset):
    def __init__(self, dataset, indices, mean, std):
        self.dataset, self.indices = dataset, indices
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        j = int(self.indices[index])
        x = self.dataset.data[j].unsqueeze(0).float().div(255)
        return (x - self.mean) / self.std, int(self.dataset.targets[j])


def run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    cm = torch.zeros((10, 10), dtype=torch.int64, device=device)
    total_loss, count = 0., 0
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(loader, 1):
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss).item() or not torch.isfinite(logits).all().item():
                raise RuntimeError('Nonfinite logits/loss; run was not completed')
            if training:
                loss.backward()
                if step == 1:
                    for name, parameter in model.named_parameters():
                        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                            raise RuntimeError(f'Missing/nonfinite gradient: {name}')
                optimizer.step()
            total_loss += loss.item() * len(y)
            count += len(y)
            cm += torch.bincount(y * 10 + logits.detach().argmax(1), minlength=100).reshape(10, 10)
            if step == 1 or step % 300 == 0:
                print(f'{"TRAIN" if training else "VAL"} {step}/{len(loader)}', flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    matrix = cm.double().cpu()
    tp = matrix.diag()
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = torch.where(denominator > 0, 2 * tp / denominator, torch.zeros_like(tp))
    return dict(loss=total_loss/count, accuracy=float(tp.sum()/count),
                macro_f1=float(f1.mean()), samples=count, seconds=seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, choices=[42], default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--model-check', type=Path, default=Path(__file__).resolve().parent/'results/model_check_v1.json')
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or not np.isfinite(a.lr) or a.lr <= 0:
        p.error('epochs, batch-size and lr must be positive')
    root = Path(__file__).resolve().parents[1]
    script_dir = Path(__file__).resolve().parent
    ex = root/'Exercises'
    out = a.output.resolve()
    if not a.resume and out.exists():
        raise FileExistsError('Choose a NEW output folder or use --resume with the original arguments')
    if a.resume and not (out/'last.pt').is_file():
        raise FileNotFoundError(f'Cannot resume: {out / "last.pt"}')
    check = json.loads(a.model_check.read_text(encoding='utf-8-sig'))
    if check.get('status') != 'passed' or check.get('purpose') != 'synthetic_implementation_check_only':
        raise ValueError('E3 model check must pass before training')
    for name in ['models.py', 'check_e3.py']:
        if check['source_sha256'][name] != sha(script_dir/name):
            raise ValueError(f'{name} differs from verified E3 model check; run check_e3.py again to a new JSON file')
    dataset_summary = json.loads((ex/'results/dataset_summary.json').read_text(encoding='utf-8-sig'))
    split_path = ex/'splits/fashion_mnist_seed42.npz'
    split_hash = sha(split_path)
    if split_hash != EXPECTED_SPLIT or split_hash != dataset_summary['split_sha256']:
        raise ValueError('Fashion-MNIST split differs from E1')
    norm = dataset_summary['normalization']
    if not (abs(float(norm['mean']) - 0.2858857184540482) < 1e-12 and
            abs(float(norm['std']) - 0.3529602921170978) < 1e-12):
        raise ValueError('Normalization differs from the verified E1 training split')
    with np.load(split_path, allow_pickle=False) as split:
        ti, vi = split['train_indices'].copy(), split['val_indices'].copy()
    for indices, size in [(ti, 54000), (vi, 6000)]:
        if indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices) != size:
            raise ValueError('Unexpected split dimensions or dtype')
    combined = np.concatenate([ti, vi])
    if not np.array_equal(np.sort(combined), np.arange(60000)):
        raise ValueError('Train/validation must be disjoint and cover all 60,000 training images')
    # Only the official training partition is opened. No test data is instantiated.
    ds = FashionMNIST(str(ex/'data'), train=True, download=False)
    if len(ds) != 60000 or tuple(ds.data.shape) != (60000, 28, 28):
        raise ValueError('Unexpected Fashion-MNIST training data')
    if a.smoke:
        ti, vi = ti[:256], vi[:128]
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if a.device == 'cuda' or (
        a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    generator = torch.Generator().manual_seed(a.seed)
    train = DataLoader(Images(ds, ti, norm['mean'], norm['std']), batch_size=a.batch_size,
                       shuffle=True, generator=generator, num_workers=0)
    # A separate generator prevents validation iteration from advancing global RNG.
    val = DataLoader(Images(ds, vi, norm['mean'], norm['std']), batch_size=a.batch_size,
                     shuffle=False, generator=torch.Generator().manual_seed(43), num_workers=0)
    architecture = dict(hidden_size=128, layers=1)
    model = build_model(a.variant, **architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=0)
    config = dict(variant=a.variant, architecture=architecture, epochs=1 if a.smoke else a.epochs,
                  requested_epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, seed=a.seed,
                  purpose='smoke_check_only' if a.smoke else 'full_train_validation',
                  split_sha256=split_hash, normalization=norm, optimizer='Adam', weight_decay=0,
                  scheduler='constant', loss='CrossEntropyLoss', precision='float32; AMP disabled',
                  augmentation='none', sequence='28 rows in top-to-bottom order; 28 features per step', pooling='last recurrent hidden state',
                  selection='highest validation accuracy; earliest tie',
                  parameters=sum(x.numel() for x in model.parameters()),
                  train_samples=len(ti), val_samples=len(vi), device=str(device),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                  models_sha256=sha(script_dir/'models.py'), train_script_sha256=sha(Path(__file__)),
                  model_check_sha256=sha(a.model_check), determinism='requested; unsupported ops warn; not bitwise guaranteed')
    def cpu_state():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    def rng_state():
        n = np.random.get_state()
        return dict(python=random.getstate(), numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]],
                    torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                    loader=generator.get_state())
    def restore_rng(rng):
        random.setstate(rng['python']); n=rng['numpy']
        np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        torch.set_rng_state(rng['torch']); generator.set_state(rng['loader'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(rng['cuda'])
    history, best, completed = [], None, 0
    peak = 0.
    def export_views():
        if history:
            temp = out/'history.csv.tmp'
            with temp.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0]))
                writer.writeheader(); writer.writerows(history)
            os.replace(temp, out/'history.csv')
        if best is not None:
            atomic_pt(out/'best.pt', best)
        atomic_json(out/'summary.json', dict(status='in_progress', purpose=config['purpose'],
            epochs_completed=completed, best_epoch=best['epoch'] if best else None,
            best_val_accuracy=best['val_accuracy'] if best else None,
            train_seconds=sum(r['train_seconds'] for r in history),
            validation_seconds=sum(r['val_seconds'] for r in history), peak_allocated_gib=peak,
            test_evaluated=False))
    def persist_last():
        atomic_pt(out/'last.pt', dict(resume_format=1, config=config, epoch=completed,
                  model=cpu_state(), optimizer=optimizer.state_dict(), history=history,
                  best=best, peak=peak, rng=rng_state()))
    out.mkdir(parents=True, exist_ok=a.resume)
    if a.resume:
        last = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
        if last.get('resume_format') != 1 or last['config'] != config:
            raise ValueError('Resume config/code/environment differs; use the original arguments/files')
        model.load_state_dict(last['model'], strict=True); optimizer.load_state_dict(last['optimizer'])
        history, best, completed, peak = last['history'], last['best'], last['epoch'], last['peak']
        restore_rng(last['rng']); del last
        export_views()
        print(f'RESUME: {completed} completed epochs; target={config["epochs"]}', flush=True)
    else:
        atomic_json(out/'config.json', config)
        persist_last(); export_views()
    # Compare initial weights without consuming data-loader RNG state.
    print(json.dumps(config, indent=2, ensure_ascii=False), flush=True)
    try:
        for epoch in range(completed+1, config['epochs']+1):
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            tr = run_epoch(model, train, optimizer, device)
            vl = run_epoch(model, val, None, device)
            if tr['samples'] != len(ti) or vl['samples'] != len(vi):
                raise RuntimeError('Sample counts differ from planned split')
            row = dict(epoch=epoch)
            row.update({f'train_{k}': v for k, v in tr.items()})
            row.update({f'val_{k}': v for k, v in vl.items()})
            history.append(row)
            if best is None or vl['accuracy'] > best['val_accuracy']:
                best = dict(model=cpu_state(), config=config, epoch=epoch,
                            val_accuracy=vl['accuracy'], validation_metrics=vl)
            completed = epoch
            if device.type == 'cuda':
                peak = max(peak, torch.cuda.max_memory_allocated()/1024**3)
            persist_last(); export_views()
            print(f'Epoch {epoch}/{config["epochs"]} | train_acc={tr["accuracy"]:.4f} | '
                  f'val_acc={vl["accuracy"]:.4f} | train_seconds={tr["seconds"]:.1f} | LAST SAVED', flush=True)
    except KeyboardInterrupt:
        print('INTERRUPTED. Use SAME arguments/output and add --resume.', flush=True)
        print('last.pt is authoritative; an unfinished epoch is repeated. No test evaluated.', flush=True)
        return
    # Verify the saved best can be deserialized and loaded before marking complete.
    saved = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    reloaded = build_model(a.variant, **architecture)
    reloaded.load_state_dict(saved['model'], strict=True)
    summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    summary.update(status='completed', checkpoint_reload='ok')
    atomic_json(out/'summary.json', summary)
    print('SMOKE CHECK: OK' if a.smoke else 'TRAINING: COMPLETE', out, flush=True)
    print('Test has not been evaluated. Select configurations using validation only.', flush=True)


if __name__ == '__main__':
    main()
