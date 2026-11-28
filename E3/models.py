"""Row-sequence classifiers for E3 Fashion-MNIST."""
import torch
from torch import nn

VARIANTS = ('lstm', 'gru')


class RowClassifier(nn.Module):
    def __init__(self, variant, hidden_size=128, layers=1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant: {variant}')
        if hidden_size < 1 or layers < 1:
            raise ValueError('hidden_size and layers must be positive')
        recurrent = nn.LSTM if variant == 'lstm' else nn.GRU
        self.recurrent = recurrent(28, hidden_size, num_layers=layers, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 10)

    @staticmethod
    def rows(images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected images [batch, 1, 28, 28]')
        return images[:, 0, :, :]

    def forward(self, images):
        _, state = self.recurrent(self.rows(images))
        hidden = state[0] if isinstance(state, tuple) else state
        return self.classifier(hidden[-1])


def build_model(variant, hidden_size=128, layers=1):
    return RowClassifier(variant, hidden_size, layers)
