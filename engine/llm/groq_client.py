"""
Minimal Groq call with a hard timeout, shared by the Codebase Investigator and
evidence reports. Uses the same GROQ_API_KEY / GROQ_MODEL settings as
engine/modules/domain_translator.py. Never used for the AI Investigator
(that one uses Google genai and is left alone).
"""

import os
import re
import threading

DEFAULT_MODEL = 'openai/gpt-oss-120b'
DEFAULT_TIMEOUT_SECONDS = 20


class LLMUnavailable(Exception):
    """No key, timeout, network failure or unusable reply. `.reason` says which."""

    def __init__(self, reason, detail=''):
        super().__init__(f'{reason}: {detail}' if detail else reason)
        self.reason = reason


def is_configured():
    return bool(os.environ.get('GROQ_API_KEY'))


def complete(system, user, timeout=DEFAULT_TIMEOUT_SECONDS, max_tokens=1500):
    """Return the model's text reply or raise LLMUnavailable."""
    key = os.environ.get('GROQ_API_KEY')
    if not key:
        raise LLMUnavailable('no_key')
    holder = {}

    def call():
        try:
            from groq import Groq
            client = Groq(api_key=key, timeout=timeout, max_retries=0)
            reply = client.chat.completions.create(
                model=os.environ.get('GROQ_MODEL', DEFAULT_MODEL),
                messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                temperature=0, max_tokens=max_tokens)
            holder['text'] = reply.choices[0].message.content or ''
        except Exception as exc:  # network, auth, rate limit, bad model name
            holder['error'] = f'{type(exc).__name__}'

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    worker.join(timeout + 1)
    if worker.is_alive():
        raise LLMUnavailable('timeout')
    if 'error' in holder:
        raise LLMUnavailable('error', holder['error'])
    return holder.get('text', '')


def extract_json(text):
    """First JSON object or array in a reply (models often wrap it in prose)."""
    import json
    text = re.sub(r'^```(?:json)?|```$', '', (text or '').strip(), flags=re.M)
    for opener, closer in (('{', '}'), ('[', ']')):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                continue
    raise LLMUnavailable('bad_json')
