"""Actionable provider errors without displaying raw responses or secrets."""


def describe_error(error):
    status = getattr(error, 'status_code', None)
    kind = type(error).__name__
    if status == 401 or kind == 'AuthenticationError':
        return 'Authentication failed (401). Check OPENAI_API_KEY and ensure the key belongs to the configured provider. A Great Learning key needs the Great Learning endpoint. Restart the app after changing settings.'
    if status == 403 or kind == 'PermissionDeniedError':
        return 'Access denied (403). Your provider account may not have permission to use this model or endpoint.'
    if status == 404 or kind == 'NotFoundError':
        return 'Model or endpoint not found (404). Check OPENAI_BASE_URL (including /v1) and confirm that your provider supports the selected model.'
    if status == 429 or kind == 'RateLimitError':
        return 'Provider limit reached (429). Check account credits/quota or wait before retrying.'
    if kind in ('APITimeoutError', 'TimeoutError'):
        return 'The provider timed out. Check connectivity and provider availability, then retry.'
    if kind == 'APIConnectionError':
        return 'Cannot connect to the provider. Check OPENAI_BASE_URL, your network, and proxy settings.'
    if status in (400, 422) or kind == 'BadRequestError':
        return 'The provider rejected the request. Confirm that the selected model supports the requested API and structured outputs. Check the configured chat and embedding model names.'
    if isinstance(status, int) and status >= 500:
        return 'The provider returned a server error. Retry when the service is available.'
    return 'An internal application error occurred. The terminal reports its exception type; share that type for diagnosis without sharing credentials.'
