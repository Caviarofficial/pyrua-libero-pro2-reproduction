import json
from pathlib import Path
import pytest
from rpent.memory.tools import _check_memory_access

def test_file_tools_allow_episode_and_reject_external_or_symlink(monkeypatch,tmp_path):
 visible=tmp_path/'episode';visible.mkdir();foreign=tmp_path/'old-report.md';foreign.write_text('private')
 monkeypatch.setenv('PYRUA_FILE_ROOTS',json.dumps([str(visible)]))
 kwargs={'memory_root':visible/'memory','memory_access':'read_only','cell_tag':None,'access':'read'}
 _check_memory_access(str(visible/'guides.md'),**kwargs)
 with pytest.raises(PermissionError):_check_memory_access(str(foreign),**kwargs)
 (visible/'escape').symlink_to(foreign)
 with pytest.raises(PermissionError):_check_memory_access(str(visible/'escape'),**kwargs)
