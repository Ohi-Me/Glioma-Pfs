"""Agreement between the two automated readers (DeepBraTumIA vs HD-GLIO-AUTO volumes, same rule, same scans)."""
import json

import numpy as np
import pandas as pd

a = pd.read_csv('reader_auto_patients.csv').set_index('patient')
b = pd.read_csv('reader_auto_patients_hdglioauto.csv').set_index('patient')
ids = a.index.intersection(b.index)
a, b = a.loc[ids], b.loc[ids]
pa = (a['auto_event'] == 1) & (a['auto_wk'] <= 26); pb = (b['auto_event'] == 1) & (b['auto_wk'] <= 26)
po = float(np.mean(pa == pb)); pe = pa.mean() * pb.mean() + (1 - pa.mean()) * (1 - pb.mean())
both = (a['auto_event'] == 1) & (b['auto_event'] == 1)
d = (b['auto_wk'] - a['auto_wk'])[both]
out = dict(patients=int(len(ids)), event_by_26wk_agreement=round(po, 3), kappa=round(float((po - pe) / (1 - pe)), 3),
           both_events=int(both.sum()), same_week=int((d == 0).sum()), median_diff_wk=float(d.median()) if len(d) else None)
json.dump(out, open('tools_compare.json', 'w'), indent=1)
print(out)
