from ...account.backend_errors import raise_for_backend_error


def _check_response_account_mode(resp: dict):
    """Raise the studio exception an addon-backend business envelope stands for.

    ``{responseId, code, errCode, errMsg}``: the codes decide (``-4`` family ends
    the session, ``-3/-6010`` is a transient adapter outage, ``-1/-1999`` is a
    retired endpoint); the mapping table lives in ``account.backend_errors``.
    """
    raise_for_backend_error(resp)
