"""Run on the actual experiment machine; no inferred hardware values."""
import json, platform, os, subprocess
from pathlib import Path
import numpy, sklearn, scipy, matplotlib
info={'python':platform.python_version(),'platform':platform.platform(),
      'processor':platform.processor(),'logical_cpus':os.cpu_count(),
      'numpy':numpy.__version__,'scikit-learn':sklearn.__version__,
      'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}
if platform.system()=='Windows':
    result=subprocess.run(['powershell','-NoProfile','-Command',
        '$c=Get-CimInstance Win32_Processor; $m=Get-CimInstance Win32_ComputerSystem; '
        '@{cpu=$c.Name;ram_bytes=$m.TotalPhysicalMemory}|ConvertTo-Json'],capture_output=True,text=True)
    if result.returncode==0:info['hardware']=json.loads(result.stdout)
    else:info['hardware_error']=result.stderr
out=Path(__file__).resolve().parent/'results'/'local_environment.json'
out.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
print(out)
