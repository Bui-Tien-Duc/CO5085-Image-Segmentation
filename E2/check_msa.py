"""Synthetic E2 checks only. Does not load Fashion-MNIST or evaluate any split."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import torch
from torch import nn
from models import (CustomMSA, ImageTokenizer, VARIANTS, build_model,
                    copy_custom_to_pytorch)


def compare(a, b, name, atol, rtol):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=name)
    return float((a.detach() - b.detach()).abs().max())


def check_attention(device, dtype):
    torch.manual_seed(42)
    tol = (1e-10, 1e-8) if dtype == torch.float64 else (2e-5, 2e-4)
    results = []
    # Both image sequence lengths are tested, with one common, arbitrary loss gradient.
    for tokens in (16, 28):
        custom = CustomMSA(64, 4, dropout=0.0).to(device=device, dtype=dtype)
        reference = nn.MultiheadAttention(64, 4, dropout=0.0, batch_first=True).to(
            device=device, dtype=dtype)
        copy_custom_to_pytorch(custom, reference)
        custom.train(); reference.train()  # Keeps comparison on differentiable paths.
        x = torch.randn(2, tokens, 64, device=device, dtype=dtype, requires_grad=True)
        xr = x.detach().clone().requires_grad_(True)
        yc, ac = custom(x, need_weights=True)
        yr, ar = reference(xr, xr, xr, need_weights=True, average_attn_weights=False)
        errors = {'output': compare(yc, yr, 'attention output', *tol),
                  'attention_weights': compare(ac, ar, 'attention probabilities', *tol)}
        upstream = torch.randn_like(yc)
        (yc * upstream).sum().backward(); (yr * upstream).sum().backward()
        errors['input_gradient'] = compare(x.grad, xr.grad, 'input gradient', *tol)
        for i, name in enumerate(('q_proj', 'k_proj', 'v_proj')):
            p = getattr(custom, name)
            errors[name + '_weight_gradient'] = compare(
                p.weight.grad, reference.in_proj_weight.grad[i*64:(i+1)*64], name+' weight gradient', *tol)
            errors[name + '_bias_gradient'] = compare(
                p.bias.grad, reference.in_proj_bias.grad[i*64:(i+1)*64], name+' bias gradient', *tol)
        for name in ('weight', 'bias'):
            errors['out_' + name + '_gradient'] = compare(
                getattr(custom.out_proj, name).grad, getattr(reference.out_proj, name).grad,
                'output projection gradient', *tol)
        results.append(dict(tokens=tokens, errors_max_abs=errors))
    print(f'MSA equivalence: OK | {device} | {dtype}', flush=True)
    return dict(device=str(device), dtype=str(dtype), atol=tol[0], rtol=tol[1], cases=results)


def check_tokenizers():
    x = torch.arange(784, dtype=torch.float32).reshape(1, 1, 28, 28)
    patch = ImageTokenizer('patch7').raw_tokens(x)
    rows = ImageTokenizer('rows').raw_tokens(x)
    assert tuple(patch.shape) == (1, 16, 49)
    assert tuple(rows.shape) == (1, 28, 28)
    for row in range(4):
        for col in range(4):
            torch.testing.assert_close(patch[0, row*4+col],
                x[0, 0, row*7:(row+1)*7, col*7:(col+1)*7].reshape(-1), atol=0, rtol=0)
    torch.testing.assert_close(rows[0], x[0, 0], atol=0, rtol=0)
    print('Tokenization ordering: OK', flush=True)


def check_full_model_equivalence():
    torch.manual_seed(42); custom = build_model('custom_patch7').double()
    torch.manual_seed(42); reference = build_model('pytorch_patch7').double()
    custom.eval(); reference.eval()
    x = torch.randn(2, 1, 28, 28, dtype=torch.float64)
    with torch.no_grad():
        error = compare(custom(x), reference(x), 'full patch classifier', 1e-9, 1e-7)
    assert sum(p.numel() for p in custom.parameters()) == sum(p.numel() for p in reference.parameters())
    print('Full patch classifier same-weight output: OK', flush=True)
    return error


def check_models(device):
    results = []
    for variant in VARIANTS:
        torch.manual_seed(42)
        model = build_model(variant).to(device)
        x = torch.randn(4, 1, 28, 28, device=device)
        labels = torch.tensor([0, 1, 2, 3], device=device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        assert tuple(logits.shape) == (4, 10)
        loss = nn.functional.cross_entropy(logits, labels)
        assert torch.isfinite(loss).item()
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all().item():
                raise AssertionError(f'Missing/nonfinite gradient: {variant} {name}')
        optimizer.step()
        model.eval()
        # In-memory serialization exercises torch.save/load without creating a training checkpoint.
        buffer = io.BytesIO()
        torch.save({'variant': variant, 'state_dict': model.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, map_location=device, weights_only=True)
        clone = build_model(saved['variant']).to(device)
        clone.load_state_dict(saved['state_dict'], strict=True); clone.eval()
        with torch.no_grad():
            error = compare(model(x), clone(x), 'checkpoint reload', 1e-6, 1e-5)
        result = dict(variant=variant, parameters=sum(p.numel() for p in model.parameters()),
                      tokens=model.tokenizer.token_count, synthetic_loss=float(loss.detach()),
                      checkpoint_reload_max_abs=error)
        print(f'{variant}: forward/backward/reload OK | parameters={result["parameters"]}', flush=True)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent/'results/msa_check_v1.json')
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(f'Use a new --output filename: {a.output}')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if a.device == 'cuda' or (
        a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print('Device:', device, '| PyTorch:', torch.__version__, flush=True)
    check_tokenizers()
    cases = [check_attention(torch.device('cpu'), torch.float64)]
    if device.type == 'cuda':
        cases.append(check_attention(device, torch.float32))
    full_error = check_full_model_equivalence()
    models = check_models(device)
    result = dict(status='passed', purpose='synthetic_implementation_check_only',
                  fashion_mnist_loaded=False, dataset_training_performed=False,
                  test_evaluated=False, torch=str(torch.__version__), python=sys.version,
                  gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                  equivalence=cases, classifier_equivalence_max_abs=full_error, models=models,
                  source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                 for name in ('models.py', 'check_msa.py')})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('MSA CHECK: OK - outputs, gradients, tokenizers, checkpoint reload', flush=True)
    print('Synthetic checks only; no Fashion-MNIST training/test evaluation performed.', flush=True)
    print('Saved:', a.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
