import json
import pytest
from generative_ai.config import GenerationConfig
from generative_ai.generation.service import Generator
from generative_ai.guardrails.validation import parse_response, prepare_evidence, validate_knowledge
from generative_ai.retrieval.hybrid import Retriever

DOC = {'id': 'KB-TEST', 'title': 'Transfer policy', 'content': 'Check the transfer status.',
       'intents': ['transfer'], 'questions': ['What status is shown?']}

@pytest.mark.parametrize('value', [[], {'answer': 'hello', 'citations': ['KB-TEST']},
    {'answer': 'hello', 'citations': ['KB-TEST'], 'needs_human': 'false'},
    {'answer': 'hello', 'citations': [], 'needs_human': False},
    {'answer': 'hello', 'citations': ['KB-TEST', 'KB-TEST'], 'needs_human': False}])
def test_invalid_schema_fails_closed(value):
    with pytest.raises(ValueError): parse_response(json.dumps(value))


def test_valid_response_and_no_untrusted_extra_fields():
    response = dict(answer=DOC['content'], citations=[DOC['id']], needs_human=False, generator='fake provider')
    result = parse_response('```json\n' + json.dumps(response) + '\n```')
    assert result['answer'] == DOC['content'] and 'generator' not in result


def test_evidence_limits_keep_complete_documents():
    assert prepare_evidence([DOC], 4, 3) == []
    assert prepare_evidence([DOC, {**DOC, 'id': 'second'}], 1, 1000) == [DOC]
    with pytest.raises(ValueError): prepare_evidence([DOC, DOC], 4, 1000)


def test_empty_evidence_and_oversized_query():
    generator = Generator(GenerationConfig(provider='extractive'))
    assert generator.generate('where is my transfer?', [])['needs_human'] is True
    assert generator.generate('transfer status', [DOC])['answer'] == DOC['content']
    with pytest.raises(ValueError): generator.generate('x' * 6501, [DOC])


@pytest.mark.parametrize('docs', [[], [DOC, DOC], [{**DOC, 'questions': []}], [{**DOC, 'title': ''}]])
def test_knowledge_validation(docs):
    with pytest.raises(ValueError): validate_knowledge(docs)


def test_retrieval_input_validation():
    retriever = Retriever([DOC])
    assert retriever.search(' ') == []
    with pytest.raises(ValueError): retriever.search('transfer', k=-1)
    with pytest.raises(ValueError): retriever.search('transfer', method='invalid')


def test_configuration_reads_current_environment(monkeypatch):
    monkeypatch.setenv('SUPPORTIQ_GENERATOR', 'ollama')
    monkeypatch.setenv('SUPPORTIQ_OLLAMA_MODEL', 'test-local-model')
    generator = Generator()
    assert generator.mode == 'ollama' and generator.config.ollama_model == 'test-local-model'
    with pytest.raises(ValueError): GenerationConfig(provider='unknown')


def test_ollama_request_and_response_without_network(monkeypatch):
    import generative_ai.generation.service as service
    class Client:
        def __init__(self, timeout): assert timeout == 90
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, json):
            assert url.endswith('/api/chat') and json['stream'] is False
            assert json['messages'][0]['role'] == 'system'
            return self
        def raise_for_status(self): pass
        def json(self): return {'message': {'content': json.dumps({'answer': DOC['content'], 'citations': [DOC['id']], 'needs_human': False})}}
    monkeypatch.setattr(service.httpx, 'Client', Client)
    result = Generator(GenerationConfig(provider='ollama')).generate('transfer status', [DOC])
    assert result['generator'] == 'ollama' and result['citations'] == [DOC['id']]


def test_diagnostics_requires_configured_auth(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from supportiq import api
    from supportiq.store import Store
    monkeypatch.setenv('SUPPORTIQ_API_TOKEN', 'test-token')
    monkeypatch.setenv('SUPPORTIQ_GENERATOR', 'extractive')
    monkeypatch.setattr(api, 'Store', lambda: Store(tmp_path / 'test.sqlite'))
    with TestClient(api.app) as client:
        assert client.get('/api/genai/diagnostics').status_code == 401
        response = client.get('/api/genai/diagnostics', headers={'Authorization': 'Bearer test-token'})
        assert response.status_code == 200
        assert response.json()['provider_connectivity'] == 'not checked'
        assert response.json()['knowledge_documents'] > 0
