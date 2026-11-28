"""Evaluate the two completed E3 runs on the official Fashion-MNIST test set."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST
from models import VARIANTS, build_model
from train_e3 import Images, EXPECTED_SPLIT


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / 'E3'
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError('Choose a new output directory to preserve previous evaluation results')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    split_hash = sha(root / 'Exercises/splits/fashion_mnist_seed42.npz')
    if split_hash != EXPECTED_SPLIT:
        raise ValueError('Split differs from the E1/E2 training split')
    shared = read_json(root / 'Exercises/results/dataset_summary.json')
    norm = shared['normalization']
    prepared = []
    # Validate every run and deserialize every checkpoint before opening test data.
    for variant in VARIANTS:
        run = source / 'results' / (variant + '_v1')
        config = read_json(run / 'config.json')
        summary = read_json(run / 'summary.json')
        with (run / 'history.csv').open(encoding='utf-8-sig', newline='') as stream:
            history = list(csv.DictReader(stream))
        if summary['status'] != 'completed' or summary['purpose'] != 'full_train_validation':
            raise ValueError(f'{variant}: training is incomplete')
        if len(history) != 10 or [int(row['epoch']) for row in history] != list(range(1, 11)) or summary['epochs_completed'] != 10:
            raise ValueError(f'{variant}: expected ten completed epochs')
        best = max(history, key=lambda row: float(row['val_accuracy']))
        checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
        if checkpoint['config'] != config or config['variant'] != variant:
            raise ValueError(f'{variant}: checkpoint/config mismatch')
        if config['models_sha256'] != sha(source / 'models.py') or config['train_script_sha256'] != sha(source / 'train_e3.py'):
            raise ValueError(f'{variant}: source files differ from training')
        if config['split_sha256'] != split_hash or config['normalization'] != norm or shared['split_sha256'] != split_hash:
            raise ValueError(f'{variant}: dataset protocol mismatch')
        if checkpoint['epoch'] != int(best['epoch']) or summary['best_epoch'] != checkpoint['epoch']:
            raise ValueError(f'{variant}: best epoch mismatch')
        if abs(checkpoint['val_accuracy'] - float(best['val_accuracy'])) > 1e-12 or abs(summary['best_val_accuracy'] - checkpoint['val_accuracy']) > 1e-12:
            raise ValueError(f'{variant}: validation accuracy mismatch')
        model = build_model(variant, **config['architecture'])
        model.load_state_dict(checkpoint['model'], strict=True)
        prepared.append((variant, run, config, summary, history, checkpoint, model))
    dataset = FashionMNIST(str(root / 'Exercises/data'), train=False, download=False)
    if len(dataset) != 10000 or tuple(dataset.data.shape) != (10000, 28, 28):
        raise ValueError('Expected 10,000 official test images')
    loader = DataLoader(Images(dataset, np.arange(10000), norm['mean'], norm['std']), batch_size=64, shuffle=False, num_workers=0)
    out.mkdir(parents=True)
    write_json(out / 'status.json', {'status': 'in_progress', 'training_performed': False})
    comparison = []
    sections = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for variant, run, config, summary, history, checkpoint, model in prepared:
        destination = out / variant
        destination.mkdir()
        model = model.to(device).eval()
        predictions = []
        total_loss = 0.0
        with torch.inference_mode():
            for step, (images, labels) in enumerate(loader, 1):
                logits = model(images.to(device))
                loss = torch.nn.functional.cross_entropy(logits, labels.to(device), reduction='sum')
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite test logits/loss')
                total_loss += loss.item()
                confidence, predicted = logits.softmax(1).max(1)
                for target, guess, probability in zip(labels.tolist(), predicted.cpu().tolist(), confidence.cpu().tolist()):
                    predictions.append(dict(index=len(predictions), target=target, prediction=guess, confidence=probability))
                if step == 1 or step % 50 == 0:
                    print(f'{variant}: TEST {step}/{len(loader)}', flush=True)
        matrix = np.zeros((10, 10), dtype=np.int64)
        for row in predictions:
            matrix[row['target'], row['prediction']] += 1
        support = matrix.sum(1)
        predicted_count = matrix.sum(0)
        tp = matrix.diagonal()
        precision = np.divide(tp, predicted_count, out=np.zeros(10), where=predicted_count > 0)
        recall = np.divide(tp, support, out=np.zeros(10), where=support > 0)
        f1 = np.divide(2 * tp, support + predicted_count, out=np.zeros(10), where=(support + predicted_count) > 0)
        metrics = dict(variant=variant, best_epoch=checkpoint['epoch'], val_accuracy=checkpoint['val_accuracy'], test_accuracy=float(tp.sum()/10000), test_macro_f1=float(f1.mean()), test_loss=total_loss/10000, test_samples=10000, parameters=config['parameters'], train_seconds=summary['train_seconds'], checkpoint_sha256=sha(run/'best.pt'), split_sha256=split_hash, normalization=norm, training_performed=False, device=str(device), torch=str(torch.__version__))
        write_json(destination/'test_metrics.json', metrics)
        write_csv(destination/'predictions.csv', predictions)
        write_csv(destination/'classification_report.csv', [dict(class_id=i, class_name=dataset.classes[i], precision=precision[i], recall=recall[i], f1=f1[i], support=int(support[i])) for i in range(10)])
        np.savetxt(destination/'confusion_matrix.csv', matrix, delimiter=',', fmt='%d')
        cmfig, ax = plt.subplots(figsize=(9, 8))
        display = ax.imshow(matrix, cmap='Blues')
        cmfig.colorbar(display, ax=ax)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=dataset.classes, yticklabels=dataset.classes, xlabel='Predicted class', ylabel='True class', title=variant)
        plt.setp(ax.get_xticklabels(), rotation=60, ha='right')
        cmfig.tight_layout()
        cmfig.savefig(destination/'confusion_matrix.png', dpi=150)
        plt.close(cmfig)
        errors = [row for row in predictions if row['target'] != row['prediction']][:16]
        samplefig, sampleaxes = plt.subplots(4, 4, figsize=(11, 10))
        for ax in sampleaxes.flat:
            ax.axis('off')
        for ax, row in zip(sampleaxes.flat, errors):
            ax.imshow(dataset.data[row['index']].numpy(), cmap='gray', vmin=0, vmax=255)
            ax.set_title(f"True: {dataset.classes[row['target']]}\nPred: {dataset.classes[row['prediction']]}", fontsize=8)
        samplefig.suptitle(variant + ' — first test errors in dataset order')
        samplefig.tight_layout()
        samplefig.savefig(destination/'error_examples.png', dpi=140)
        plt.close(samplefig)
        for ax, metric in zip(axes, ['loss', 'accuracy']):
            for partition, style in [('train', '--'), ('val', '-')]:
                ax.plot(range(1, 11), [float(row[partition+'_'+metric]) for row in history], style, label=variant+' '+partition)
            ax.set(xlabel='Epoch', ylabel=metric)
        comparison.append({key: metrics[key] for key in ['variant', 'best_epoch', 'val_accuracy', 'test_accuracy', 'test_macro_f1', 'test_loss', 'parameters', 'train_seconds']})
        sections.append(f'<h2>{html.escape(variant)}</h2><img src="{variant}/confusion_matrix.png"><img src="{variant}/error_examples.png">')
        print(f"{variant}: Accuracy={metrics['test_accuracy']:.4f} | Macro-F1={metrics['test_macro_f1']:.4f}", flush=True)
        model.cpu()
    for ax in axes:
        ax.legend(fontsize=6)
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out/'training_curves.png', dpi=170)
    plt.close(fig)
    write_csv(out/'comparison.csv', comparison)
    baselines = [dict(model='MLP E1', test_accuracy=0.884, test_macro_f1=0.8831160545061246, parameters=235146, source='Previously verified E1 evaluation'), dict(model='CNN E1', test_accuracy=0.9128, test_macro_f1=0.9126217596821125, parameters=206922, source='Previously verified E1 evaluation')]
    baselines += [dict(model=r['variant']+' E3', test_accuracy=r['test_accuracy'], test_macro_f1=r['test_macro_f1'], parameters=r['parameters'], source='Current E3 evaluation') for r in comparison]
    write_csv(out/'comparison_with_e1.csv', baselines)
    write_json(out/'comparison.json', comparison)
    header = '<tr><th>Variant</th><th>Best epoch</th><th>Val accuracy</th><th>Test accuracy</th><th>Test Macro-F1</th><th>Parameters</th><th>Train seconds</th></tr>'
    rows = ''.join(f"<tr><td>{r['variant']}</td><td>{r['best_epoch']}</td><td>{r['val_accuracy']:.2%}</td><td>{r['test_accuracy']:.2%}</td><td>{r['test_macro_f1']:.2%}</td><td>{r['parameters']}</td><td>{r['train_seconds']:.2f}</td></tr>" for r in comparison)
    report = '<!doctype html><meta charset="utf-8"><title>E3 evaluation</title><style>body{font-family:Arial;max-width:1100px;margin:30px auto}td,th{border:1px solid #bbb;padding:8px}table{border-collapse:collapse}img{max-width:100%}</style><h1>E3 — Fashion-MNIST</h1><p>Bùi Tiến Đức — 2680018 — CO5085</p><p>54,000 train / 6,000 validation / 10,000 test. Best checkpoint selected by validation accuracy, earliest tie. One seed (42), ten epochs. GPU numerical variation may affect reproducibility. Training times cover training loops only.</p><table>'+header+rows+'</table><p>Compare LSTM and GRU on the same 28-row representation. Compare against the previously evaluated MLP and CNN baselines from E1. Discuss parameter counts, test errors and the limits of one seed.</p><img src="training_curves.png">'+''.join(sections)
    report += '<h2>E1 baseline comparison</h2><p>E1 results below are previously verified values supplied in this project. Both E1 and E3 use the same Fashion-MNIST split. Training durations are not compared here.</p><table><tr><th>Model</th><th>Test Accuracy</th><th>Macro-F1</th><th>Parameters</th></tr>'
    report += ''.join(f"<tr><td>{r['model']}</td><td>{r['test_accuracy']:.2%}</td><td>{r['test_macro_f1']:.2%}</td><td>{r['parameters']}</td></tr>" for r in baselines) + '</table>'
    (out/'E3_report.html').write_text(report, encoding='utf-8')
    write_json(out/'status.json', {'status': 'completed', 'training_performed': False, 'test_samples_per_variant': 10000, 'variants': list(VARIANTS), 'evaluation_script_sha256': sha(Path(__file__))})
    print('EVALUATION COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
