"""HTTP layer for the Tremor platform.

Named `platform_api`, not `platform`: the standard library already owns that
name, and shadowing it breaks any dependency that imports it (librosa does,
transitively). The cost of the clearer name is one underscore.
"""

__all__ = ["service"]
