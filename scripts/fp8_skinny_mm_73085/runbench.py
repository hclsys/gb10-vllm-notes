import shim, runpy, sys
sys.argv=["bench"]+sys.argv[1:]
runpy.run_path("bench.py", run_name="__main__")
