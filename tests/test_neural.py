import pytest
import torch
from ml.neural import IntentNetwork,encode,vocabulary

@pytest.mark.parametrize('architecture',['mlp','textcnn','bilstm'])
def test_network_padding_and_gradients(architecture):
    torch.manual_seed(42)
    vocab=vocabulary(['my transfer failed','card is lost'])
    x=encode(['my transfer failed',''],vocab,length=10)
    model=IntentNetwork(len(vocab),4,architecture);out=model(x)
    assert out.shape==(2,4) and torch.isfinite(out).all()
    out.sum().backward()
    assert model.embedding.weight.grad is not None
    assert torch.equal(model.embedding.weight.grad[0],torch.zeros(96))

def test_vocab_does_not_see_validation_words():
    vocab=vocabulary(['training words only'])
    assert encode(['unseenword'],vocab)[0,0].item()==1
