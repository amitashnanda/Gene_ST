"""Run one step of code_multi on the old patch sets only (run_old_patches.sh): the step's RESULTS.glob sees only .../old_patches folders, so its tables and checks cover
these sets (the section's other results are neither read nor rewritten). Usage, from code_multi with IA_SAMPLE set: python only_old_patches.py <step.py> [step options]."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import common  # noqa: E402


class OnlyOld(type(common.RESULTS)):
    def glob(self, pattern, **kw):
        return (p for p in super().glob(pattern, **kw) if "/old_patches" in str(p))


common.RESULTS = OnlyOld(str(common.RESULTS))
step = sys.argv[1]
sys.argv = [step] + sys.argv[2:]
spec = importlib.util.spec_from_file_location("__main__", step)                # the step runs as the main program (its own __main__ block)
m = importlib.util.module_from_spec(spec)
sys.modules["__main__"] = m                                                # so that worker processes find its functions
spec.loader.exec_module(m)
