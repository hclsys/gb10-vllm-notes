import sys, torch, pytest
torch.ops.load_library(sys.argv[1]); sys.exit(pytest.main(sys.argv[2:]))
