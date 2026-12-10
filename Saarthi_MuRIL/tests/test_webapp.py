"""The local UI accepts only bounded JSON and never expands proposal actions."""
import http.client
import json
import threading
from pathlib import Path

import pytest

from serve_ui import LocalServer, parse_input


class FakeReader:
    config={'version':3,'sos_threshold':.3,'target_margin':.5}
    def predict_many(self, texts):
        if texts==['too many tokens']:raise ValueError('Transcript exceeds 128 tokens.')
        return [{'text':text,'intent':'APPOINTMENT_LOOKUP','intent_score':.7,'entities':[],
                 'status':'interpretation_proposal','development_next_step':'validate_read_with_care_service'} for text in texts]


@pytest.fixture
def server():
    httpd=LocalServer(('127.0.0.1',0),FakeReader())
    thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
    yield httpd
    httpd.shutdown();httpd.server_close();thread.join(timeout=2)


def request(server, method, path, body=None, headers=None):
    connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
    connection.request(method,path,body=body,headers=headers or {})
    response=connection.getresponse();result=(response.status,dict(response.getheaders()),response.read());connection.close();return result


@pytest.mark.parametrize('payload',[{},[],{'text':None},{'text':[]},{'text':''},{'text':'  '},{'text':'x'*4097}])
def test_invalid_text_rejected(payload):
    with pytest.raises(ValueError):parse_input(json.dumps(payload).encode())


def test_input_unicode_preserved():
    text='  माझी भेट कधी? 😀'
    assert parse_input(json.dumps({'text':text}).encode())==text


def test_page_and_status(server):
    status,headers,body=request(server,'GET','/')
    assert status==200 and b'Saarthi' in body
    assert headers['Cache-Control']=='no-store'
    status,_,body=request(server,'GET','/api/status')
    assert status==200 and json.loads(body)['ready'] is True


def test_predict_returns_exact_proposal_array(server):
    status,headers,body=request(server,'POST','/api/predict',json.dumps({'text':'When is my appointment?'}),{'Content-Type':'application/json'})
    assert status==200 and float(headers['X-Inference-Ms'])>=0
    rows=json.loads(body)
    assert set(rows[0])=={'text','intent','intent_score','entities','status','development_next_step'}
    assert rows[0]['status']=='interpretation_proposal'


def test_model_validation_error_exposed_as_422(server):
    status,_,body=request(server,'POST','/api/predict',json.dumps({'text':'too many tokens'}),{'Content-Type':'application/json'})
    assert status==422 and '128 tokens' in json.loads(body)['error']


def test_cross_origin_request_rejected(server):
    status,_,_=request(server,'POST','/api/predict','{"text":"hello"}',{'Content-Type':'application/json','Origin':'https://unrelated.example'})
    assert status==403


def test_host_rebinding_rejected(server):
    status,_,_=request(server,'GET','/',headers={'Host':'unrelated.example'})
    assert status==403


def test_wrong_content_type_rejected(server):
    assert request(server,'POST','/api/predict','hello',{'Content-Type':'text/plain'})[0]==415


def test_bad_json_and_unknown_route(server):
    assert request(server,'POST','/api/predict','{',{'Content-Type':'application/json'})[0]==400
    assert request(server,'GET','/../requirements.txt')[0]==404


def test_large_body_rejected(server):
    assert request(server,'POST','/api/predict','x'*33000,{'Content-Type':'application/json'})[0]==413


def test_deep_json_returns_a_json_error_instead_of_dropping_connection(server):
    body='{"text":'+'['*10000+'0'+']'*10000+'}'
    status,_,response=request(server,'POST','/api/predict',body,{'Content-Type':'application/json'})
    assert status==400 and 'error' in json.loads(response)
