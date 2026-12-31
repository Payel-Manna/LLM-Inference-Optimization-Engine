"""Small import shim so storage unit tests can run without Transformers installed.

When Transformers is available, adapters inherit its real Cache base class.
The fallback is deliberately minimal and is only useful for CPU unit tests of
our own cache implementations; loading a Hugging Face model still requires
Transformers.
"""

try:  # pragma: no cover - exercised in the user's model environment
    from transformers.cache_utils import Cache as Cache
except ImportError:  # pragma: no cover - fallback exercised in minimal CI
    class Cache:
        def __init__(self, layers=None, **kwargs):
            self.layers = [] if layers is None else layers
