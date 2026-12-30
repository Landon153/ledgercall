"""Exercise real LoRA and safetensors on a tiny offline model in CI."""

import pytest

torch = pytest.importorskip("torch")


def test_row_scales():
    from ledgercall.quantize import RowInt8

    layer = torch.nn.Linear(3, 2, bias=False)
    layer.weight.data.copy_(torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.01, 1.0]]))
    packed = RowInt8(layer)
    assert packed.packed.dtype == torch.int8
    x = torch.eye(3)
    torch.testing.assert_close(packed(x), layer(x), atol=1 / 254, rtol=0)


def test_round_trip(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast

    from ledgercall import model
    from ledgercall.cases import examples
    from ledgercall.quantize import export, load_router

    local = tmp_path / "tiny"
    words = ["<unk>", "<end>", "A", "B", "C", "D", "January", "travel"]
    vocab = {w: i for i, w in enumerate(words)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<end>")
    tok.save_pretrained(local)
    cfg = LlamaConfig(
        vocab_size=len(words),
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        tie_word_embeddings=True,
    )
    LlamaModel(cfg).save_pretrained(local)
    monkeypatch.setattr(model, "examples", lambda split: examples(split)[::132])
    out = tmp_path / "run"
    model.train(out, local=local, epochs=1, batch_size=4)
    assert (out / "adapter/adapter_model.safetensors").is_file()
    export(out / "merged", out / "packed")
    inputs = ["January travel", "March meals"]
    expected = load_router(out / "merged").logits(inputs)
    actual = load_router(out / "packed").logits(inputs)
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0)
