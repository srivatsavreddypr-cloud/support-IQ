from fastapi.testclient import TestClient
from supportiq import api
from supportiq.store import Store


def client_for(tmp_path,monkeypatch):
    monkeypatch.setattr(api,'Store',lambda:Store(tmp_path/'test.sqlite'))
    return TestClient(api.app)

def test_session_feedback_review_persistence(tmp_path,monkeypatch):
    with client_for(tmp_path,monkeypatch) as c:
        response=c.post('/api/chat',json={'message':'weather forecast Tokyo tomorrow'})
        assert response.status_code==200
        value=response.json();sid=value['session_id']
        assert c.get('/api/sessions/'+sid).json()[0]['query']=='weather forecast Tokyo tomorrow'
        assert c.post('/api/messages/'+value['message_id']+'/feedback',json={'value':1}).status_code==200
        reviews=c.get('/api/reviews').json();assert len(reviews)==1
        assert c.patch('/api/reviews/'+reviews[0]['id'],json={'state':'resolved','note':'Checked'}).status_code==200
        assert c.get('/api/reviews').json()[0]['state']=='resolved'
        assert c.get('/api/stats').json()['open_reviews']==0
    assert Store(tmp_path/'test.sqlite').messages(sid)

def test_validation_and_unknown_ids(tmp_path,monkeypatch):
    with client_for(tmp_path,monkeypatch) as c:
        assert c.post('/api/chat',json={'message':'  '}).status_code==422
        assert c.post('/api/chat',json={'message':'a'*3001}).status_code==422
        assert c.post('/api/chat',json={'message':'hello there','session_id':'missing'}).status_code==404
        assert c.get('/api/sessions/missing').status_code==404
        assert c.patch('/api/reviews/missing',json={'state':'deleted'}).status_code==422
        assert c.post('/api/messages/missing/feedback',json={'value':1}).status_code==404

def test_bearer_auth(tmp_path,monkeypatch):
    monkeypatch.setenv('SUPPORTIQ_API_TOKEN','test-secret')
    with client_for(tmp_path,monkeypatch) as c:
        assert c.get('/api/health').status_code==200
        assert c.get('/api/knowledge').status_code==401
        assert c.get('/api/knowledge',headers={'Authorization':'Bearer wrong'}).status_code==401
        assert c.get('/api/knowledge',headers={'Authorization':'Bearer test-secret'}).status_code==200
