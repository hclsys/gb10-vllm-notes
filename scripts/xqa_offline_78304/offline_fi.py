# hide the prebuilt flashinfer packages, block the network, log every http try
import sys, requests
for m in ("flashinfer_cubin", "flashinfer_jit_cache"): sys.modules[m] = None
calls = []
def _no(*a, **k): calls.append(a); raise requests.ConnectionError("offline")
requests.get = _no; requests.Session.request = _no
def pytest_terminal_summary(terminalreporter): terminalreporter.write_line(f"HTTP tries: {len(calls)} {calls[:3]}")
