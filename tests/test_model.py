import torch

from translator import Transformer


def tiny_model():
    return Transformer(
        d_model=32,
        ffn_hidden=64,
        num_heads=4,
        drop_prob=0.0,
        num_layers=2,
        max_sequence_length=20,
        english_vocab_size=30,
        punjabi_vocab_size=35,
    )


def test_forward_shape():
    model = tiny_model()

    src = torch.randint(0, 30, (2, 10))
    tgt = torch.randint(0, 35, (2, 8))

    output = model(src, tgt)

    assert output.shape == (2, 8, 35)
    assert torch.isfinite(output).all()


def test_architecture_depth():
    model = tiny_model()

    assert len(model.encoder.layers) == 2
    assert len(model.decoder.layers) == 2


def test_output_vocabulary():
    model = tiny_model()

    assert model.linear.out_features == 35