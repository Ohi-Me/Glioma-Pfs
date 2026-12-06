"""Sample-size check for every included phase II trial: the number of patients in the group in which the reported PFS6 was
estimated (arm, cohort, part or stage), with a supporting quotation, compared with the extracted n_enrolled.
Background: for 4 of the 8 worked examples the extracted n was total enrolment of a multi-arm or multi-part trial.
Model part: writes n_check_raw.jsonl. Comparison (python n_check.py --compare): writes n_check.csv, n_check.json.
Accepted corrections are applied only after hand review, through n_overrides.csv (read by analyse.py)."""
import difflib
import json
import os
import re
import sys

import csv

MODEL = os.environ.get('LLM_MODEL', 'Qwen3.8-27B-FP8')
MAXLEN = int(os.environ.get('LLM_MAXLEN', '20480'))
DOC_TOK = MAXLEN - 2500

FIELDS = {
    'quote_n': 'verbatim sentence(s) from the report that give the number of patients in that group (copy exactly)',
    'group': 'short description of the group in which the PFS6 above was estimated (e.g. "all patients", "arm D (80 mg weekly)", '
             '"cohort 1", "phase II stage 1", "glioblastoma cohort")',
    'n_pfs6': 'number of patients in that group, i.e. the denominator or analysis population of that PFS6 (integer), or null',
    'n_total': 'total number of patients enrolled in the whole study, all arms, parts and phases (integer), or null',
    'multi_group': 'true if the report gives PFS6 or efficacy separately for more than one arm, cohort, dose group, part or phase, else false',
}


def prompt(text, pfs6, quote):
    spec = '\n'.join(f'- "{k}": {v}' for k, v in FIELDS.items())
    return (f'Report:\n"""\n{text}\n"""\n\nThis report gives a 6-month progression-free survival (PFS6) of {pfs6}%, stated in: "{quote}".\n'
            f'Identify the group of patients in which this PFS6 was estimated and its size. Fields, in this order:\n{spec}\n'
            'Derive each value only from the text. Output a single JSON object with these keys.')


def parse(s):
    s = s.split('</think>')[-1].strip()
    i = s.find('{')
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(s[i:])[0]
    except Exception:
        return None


norm = lambda s: re.sub(r'\s+', ' ', str(s).lower().replace(' ', ' ').replace(' ', ' ').replace('−', '-').replace('–', '-')).strip()


def trials():   # csv module, so the model step needs only vLLM
    class Rows(list):
        def iterrows(self):
            return enumerate(self)
    return Rows(r for r in csv.DictReader(open("p23_trials.csv", encoding="utf-8")) if str(r.get("inc")) == "True")


def docs():
    D = {}
    for line in open('docs.jsonl', encoding='utf-8'):
        d = json.loads(line)
        if str(d.get('doc_id', '')).startswith('p2_'):
            D.setdefault(str(d['pmid']), []).append((d.get('title', '') or '') + '\n' + (d.get('text', '') or ''))
    return {k: '\n'.join(v) for k, v in D.items()}


def run_model():
    from vllm import LLM, SamplingParams
    T, D = trials(), docs()
    util = os.environ.get("LLM_GPU_UTIL", "0.92")
    if util == "auto":   # the slice may already hold memory: ask for what is free, minus a margin
        import torch
        fr, tot = torch.cuda.mem_get_info()
        util = round(fr / tot - 0.04, 3)
        print("free", round(fr / 2**30, 1), "of", round(tot / 2**30, 1), "GiB, util", util, flush=True)
    llm = LLM(model=MODEL, max_model_len=MAXLEN, gpu_memory_utilization=float(util),
              max_num_seqs=int(os.environ.get('LLM_SEQS', '16')), cpu_offload_gb=float(os.environ.get('LLM_CPU_OFFLOAD_GB', '0')),
              kv_cache_dtype='fp8', enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer()

    def cut(text):
        ids = tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= DOC_TOK else tok.decode(ids[:DOC_TOK]) + ' [truncated]'

    items = []
    for _, r in T.iterrows():
        t = D.get(str(r['pmid']))
        if t:
            items.append((str(r['pmid']), [{'role': 'user', 'content': prompt(cut(t), r['pfs6'], r.get('quote_pfs6'))}]))
    sp = SamplingParams(temperature=0, max_tokens=900)
    outs = llm.chat([c for _, c in items], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
    with open('n_check_raw.jsonl', 'w', encoding='utf-8') as fh:
        for (pm, _), o in zip(items, outs):
            fh.write(json.dumps(dict(pmid=pm, raw=o.outputs[0].text, parsed=parse(o.outputs[0].text))) + '\n')
    print('model done', len(items), flush=True)


def num(x):
    try:
        return float(str(x).replace(',', '').strip())
    except Exception:
        return float('nan')


def compare():
    import pandas as pd
    T, D = trials(), docs()
    R = {j['pmid']: (j['parsed'] or {}) for j in map(json.loads, open('n_check_raw.jsonl', encoding='utf-8'))}
    rows = []
    for _, r in T.iterrows():
        pm = str(r['pmid']); p = R.get(pm, {}); src = norm(D.get(pm, ''))
        q = norm(p.get('quote_n', '') or '')
        if q and q in src:
            qm = 1.0
        elif q:
            m = difflib.SequenceMatcher(None, src, q, autojunk=False).find_longest_match(0, len(src), 0, len(q))
            qm = round(m.size / len(q), 2)
        else:
            qm = None
        n_old, n_new, n_tot = num(r['n_enrolled']), num(p.get('n_pfs6')), num(p.get('n_total'))
        pf = num(r['pfs6'])
        k = pf * n_new / 100 if n_new == n_new else float('nan')
        in_quote = bool(q) and n_new == n_new and re.search(rf'(?<![\d.]){int(n_new)}(?![\d.])', q) is not None
        differs = bool(n_new == n_new and n_old == n_old and abs(n_new - n_old) >= 1)
        rows.append(dict(pmid=pm, year=r.get('year'), drug=r.get('investigational'), text_source=r.get('text_source'), pfs6=pf,
                         n_enrolled=n_old, n_pfs6=n_new, n_total=n_tot, group=p.get('group'), multi_group=p.get('multi_group'),
                         quote_n=p.get('quote_n'), quote_match=qm, n_in_quote=in_quote,
                         events_implied=round(k, 2) if k == k else None, differs=differs,
                         candidate=bool(differs and n_new < n_old and (qm or 0) >= 0.9 and in_quote)))
    C = pd.DataFrame(rows)
    C.to_csv('n_check.csv', index=False)
    out = dict(trials=len(C), parsed=int(C.n_pfs6.notna().sum()), same=int((~C.differs & C.n_pfs6.notna()).sum()),
               differs=int(C.differs.sum()), smaller_than_enrolled=int((C.differs & (C.n_pfs6 < C.n_enrolled)).sum()),
               candidates_for_review=int(C.candidate.sum()), multi_group=int(C.multi_group.astype(str).str.lower().eq('true').sum()))
    json.dump(out, open('n_check.json', 'w'), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':   # vLLM starts worker processes with spawn, which re-imports this file
    if '--compare' in sys.argv:
        compare()
    else:
        run_model()
