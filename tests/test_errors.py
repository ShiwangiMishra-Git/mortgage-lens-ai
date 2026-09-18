from underwriting.errors import describe_error
from underwriting.runtime import check_connection
import pytest


@pytest.mark.parametrize('status,expected', [(401, 'Authentication'), (403, 'Access denied'), (404, 'not found'), (429, 'limit reached'), (400, 'rejected'), (503, 'server error')])
def test_provider_errors_hide_response(status, expected):
    error = RuntimeError('PRIVATE-KEY-AND-REQUEST-DATA')
    error.status_code = status
    message = describe_error(error)
    assert expected in message
    assert 'PRIVATE' not in message


def test_unknown_error_hides_response():
    assert 'PRIVATE' not in describe_error(RuntimeError('PRIVATE'))


def test_connection_check_without_key_does_not_call_api(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    assert 'OPENAI_API_KEY' in check_connection()
