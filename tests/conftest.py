"""Pytest session initialization ensuring Qiskit Aer DLLs load cleanly on Windows."""

try:
    import qiskit_aer  # noqa: F401
except Exception:
    pass
