# Tokenizer facade: use tiktoken when available, else a pure-Python fallback.
# The fallback only estimates token counts (logging / limit checks).
from __future__ import annotations
import re

class _FallbackEncoding:
    # Heuristic: runs of non-ASCII chars ~1 token each; ASCII ~4 chars per token.
    name = 'weakagent-fallback'
    _CJK_RE = re.compile('[^ -~]+')

    def encode(self, text, **kwargs):
        if not text:
            return []
        tokens = []
        pos = 0
        for m in self._CJK_RE.finditer(text):
            if m.start() > pos:
                tokens.extend(self._encode_plain(text[pos:m.start()]))
            tokens.extend([0] * len(m.group()))
            pos = m.end()
        if pos < len(text):
            tokens.extend(self._encode_plain(text[pos:]))
        return tokens

    @staticmethod
    def _encode_plain(text):
        n = max(1, (len(text) + 3) // 4)
        return [0] * n

    def decode(self, tokens, **kwargs):
        return ''

try:
    import tiktoken
    _HAS_TIKTOKEN = True
except Exception:
    tiktoken = None
    _HAS_TIKTOKEN = False


def get_tokenizer(model=None):
    if _HAS_TIKTOKEN:
        if model:
            try:
                return tiktoken.encoding_for_model(model)
            except KeyError:
                pass
        return tiktoken.get_encoding('cl100k_base')
    return _FallbackEncoding()


__all__ = ['get_tokenizer', '_HAS_TIKTOKEN']
