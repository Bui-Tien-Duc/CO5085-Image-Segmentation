"""Synthetic row ordering, gradients, optimizer update and checkpoint reload checks."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import torch
from models import VARIANTS, RowClassifier, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results/model_check_v1.json')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output JSON to preserve prior checks')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    source = Path(__file__).resolve().parent
    ordered = torch.arange(784).reshape(1, 1, 28, 28)
    rows = RowClassifier.rows(ordered)
    torch.testing.assert_close(rows[0, 0], torch.arange(28))
    torch.testing.assert_close(rows[0, 27], torch.arange(756, 784))
    results = []
    print('Device:', device, '| PyTorch:', torch.__version__, flush=True)
    print('Row ordering: OK', flush=True)
    for variant in VARIANTS:
        model = build_model(variant).to(device)
        images = torch.randn(4, 1, 28, 28, device=device, requires_grad=True)
        labels = torch.tensor([0, 2, 5, 9], device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        output = model(images)
        if output.shape != (4, 10):
            raise RuntimeError('Unexpected output shape')
        loss = torch.nn.functional.cross_entropy(output, labels)
        loss.backward()
        if not torch.isfinite(loss) or images.grad is None or not torch.isfinite(images.grad).all():
            raise RuntimeError('Invalid loss or input gradient')
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f'Invalid gradient: {name}')
        optimizer.step()
        model.eval()
        with torch.no_grad():
            expected = model(images)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        reloaded = build_model(variant).to(device).eval()
        reloaded.load_state_dict(torch.load(buffer, map_location=device, weights_only=True), strict=True)
        with torch.no_grad():
            actual = reloaded(images)
        torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)
        parameters = sum(p.numel() for p in model.parameters())
        results.append(dict(variant=variant, parameters=parameters, reload_max_abs_error=(expected-actual).abs().max().item()))
        print(f'{variant}: forward/backward/update/reload OK | parameters={parameters}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(status='passed', purpose='synthetic_implementation_check_only', test_evaluated=False, device=str(device), torch=str(torch.__version__), results=results, source_sha256={name: hashlib.sha256((source/name).read_bytes()).hexdigest() for name in ['models.py', 'check_e3.py']})
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('E3 CHECK: OK', args.output, flush=True)


if __name__ == '__main__':
    main()
