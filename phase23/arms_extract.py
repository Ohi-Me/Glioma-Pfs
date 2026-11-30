"""Revision R3, step 1 (GPU): arm-level extraction from the randomised-trial reports (docs.jsonl, kind == 'rand').
For every arm: treatment, control flag, n, PFS6, median PFS, median OS, and for the trial the assessment procedure
(reader, criteria, confirmation, MRI interval), plus PFS by investigator AND by central review when both are reported.
Two independently worded passes (A, B); trials whose arm tables disagree are re-read once with both answers shown (C).
Values are model pre-fills for human verification. Writes arms_passA/B/C.jsonl, arms_final.jsonl, arms_log.json, arms_done.flag."""
import json
import os
import sys
import time

from vllm import LLM, SamplingParams

from llm_extract import SYS, parse

MODEL = os.environ.get('LLM_MODEL', 'Qwen3.8-27B-FP8')
MAXLEN = int(os.environ.get('LLM_MAXLEN', '20480'))
DOC_TOK = MAXLEN - 3500

ARM = {
    'label': 'arm name as written',
    'agents': 'list of all drugs/interventions in this arm, generic names, lower case',
    'is_control': 'true if this is the control/standard arm, else false',
    'n': 'patients randomised to this arm (integer) or null',
    'pfs6_percent': '6-month progression-free survival of this arm in percent (number) or null if not reported',
    'median_pfs_months': 'median progression-free survival of this arm in months (number) or null',
    'median_os_months': 'median overall survival of this arm in months (number) or null',
    'pfs6_central_percent': 'PFS6 by central/independent review for this arm if reported separately, else null',
    'pfs6_investigator_percent': 'PFS6 by investigator/local assessment for this arm if reported separately, else null',
    'median_pfs_central_months': 'median PFS by central/independent review if reported separately, else null',
    'median_pfs_investigator_months': 'median PFS by investigator/local assessment if reported separately, else null'}
TRIAL = {
    'setting': 'one of "recurrent", "newly diagnosed", "other"',
    'tumour': 'one of "glioblastoma", "high-grade glioma (mixed)", "other"',
    'phase': 'one of "II", "II/III", "III", "other"',
    'is_randomized': 'true if patients were randomly assigned, else false',
    'reader': 'who determined progression for the main PFS analysis: "investigator/local", "central/independent", "both", "not stated"',
    'response_criteria': 'one of "Macdonald", "RANO", "mRANO", "iRANO", "RANO 2.0", "RECIST", "other", "not stated"',
    'confirmation_required': 'whether progression had to be confirmed by a later scan: "yes", "no", "not stated"',
    'mri_interval_weeks': 'planned interval between tumour assessments in weeks (number) or null',
    'quote_arms': 'exact short quotation (max 50 words) giving the arm PFS results, or null'}


def spec(d):
    return '\n'.join(f'  - "{k}": {v}' for k, v in d.items())


def prompt(text, variant):
    body = (f'Trial-level keys:\n{spec(TRIAL)}\nKey "arms": a list with one object per randomised arm, each with keys:\n{spec(ARM)}')
    if variant == 'A':
        return f'Read the randomised trial report below and extract the data.\n{body}\n\nReport:\n"""\n{text}\n"""\n\nReturn one JSON object.'
    return (f'Report:\n"""\n{text}\n"""\n\nFirst find the sentences or table rows that give each arm\'s survival results and the methods of tumour '
            f'assessment, then fill in the values from them only. Report every arm separately; never pool arms. Use null when a value is not '
            f'given.\n{body}\nOutput a single JSON object.')


def num(x):
    try:
        return float(x)
    except Exception:
        return None


def arm_key(a):
    return '|'.join(sorted(str(g).strip().lower() for g in (a.get('agents') or []))) if isinstance(a, dict) else ''


def agree(a, b):
    """Arm tables agree if the same arms are present and PFS6 / median PFS match closely."""
    if not a or not b:
        return False
    A = {arm_key(x): x for x in (a.get('arms') or []) if isinstance(x, dict)}
    B = {arm_key(x): x for x in (b.get('arms') or []) if isinstance(x, dict)}
    if set(A) != set(B):
        return False
    for k in A:
        for f, tol in (('pfs6_percent', 1.0), ('median_pfs_months', 0.2), ('pfs6_central_percent', 1.0), ('pfs6_investigator_percent', 1.0)):
            x, y = num(A[k].get(f)), num(B[k].get(f))
            if (x is None) != (y is None) or (x is not None and abs(x - y) > tol):
                return False
    return str(a.get('setting')).lower() == str(b.get('setting')).lower()


if __name__ == '__main__':
    docs = [d for d in map(json.loads, open('docs.jsonl', encoding='utf-8')) if d['kind'] == 'rand']
    if len(sys.argv) > 1:
        docs = docs[:int(sys.argv[1])]
    t0 = time.time()
    llm = LLM(model=MODEL, max_model_len=MAXLEN, gpu_memory_utilization=float(os.environ.get('LLM_GPU_UTIL', '0.92')),
              max_num_seqs=int(os.environ.get('LLM_SEQS', '16')), cpu_offload_gb=float(os.environ.get('LLM_CPU_OFFLOAD_GB', '0')),
              kv_cache_dtype='fp8', enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer()
    print('model loaded', round(time.time() - t0), 's', flush=True)
    sp = SamplingParams(temperature=0, max_tokens=2500)
    sp_retry = SamplingParams(temperature=0.3, max_tokens=2500, seed=1)
    CHUNK = int(os.environ.get('LLM_CHUNK', '24'))
    DEADLINE = float(os.environ.get('LLM_DEADLINE', '0')) or float('inf')

    def cut(text):
        ids = tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= DOC_TOK else tok.decode(ids[:DOC_TOK]) + ' [truncated]'

    def read(fn):
        return {j['doc_id']: j for j in map(json.loads, open(fn, encoding='utf-8'))} if os.path.exists(fn) else {}

    def run(fn, items):
        have = read(fn)
        todo = [(d, c) for d, c in items if d['doc_id'] not in have]
        print(fn, 'already', len(have), 'todo', len(todo), flush=True)
        for i in range(0, len(todo), CHUNK):
            if time.time() > DEADLINE:
                print('deadline reached; stopping to resume in the next job', flush=True)
                sys.exit(10)
            part = todo[i:i + CHUNK]
            outs = llm.chat([c for _, c in part], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
            raw = [o.outputs[0].text for o in outs]
            bad = [j for j, r in enumerate(raw) if parse(r) is None]
            if bad:
                for j, o in zip(bad, llm.chat([part[j][1] for j in bad], sp_retry, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)):
                    raw[j] = o.outputs[0].text
            with open(fn, 'a', encoding='utf-8') as f:
                for (d, _), r in zip(part, raw):
                    f.write(json.dumps(dict(doc_id=d['doc_id'], pmid=d['pmid'], text_source=d['text_source'], parsed=parse(r)), ensure_ascii=False) + '\n')
            print(fn, min(i + CHUNK, len(todo)), '/', len(todo), round((time.time() - t0) / 60, 1), 'min', flush=True)
        return {k: j['parsed'] for k, j in read(fn).items()}

    msg = lambda t: [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': t}]
    res, log = {}, {}
    for v in ('A', 'B'):
        res[v] = run(f'arms_pass{v}.jsonl', [(d, msg(prompt(cut(d['text']), v))) for d in docs])
        log[v] = dict(n=len(docs), parsed=sum(x is not None for x in res[v].values()), minutes=round((time.time() - t0) / 60, 1))
    byid = {d['doc_id']: d for d in docs}
    dis = [k for k in res['A'] if not agree(res['A'][k], res['B'].get(k))]
    items = [(byid[k], msg(f'Report:\n"""\n{cut(byid[k]["text"])}\n"""\n\nTwo independent extractions of this randomised trial disagree.\n'
                            f'Extraction 1: {json.dumps(res["A"][k])}\nExtraction 2: {json.dumps(res["B"].get(k))}\n'
                            f'Re-read the report and give the correct extraction with the same keys (trial-level keys plus "arms"). '
                            f'Use null when a value is not given. Output one JSON object.')) for k in dis]
    resC = run('arms_passC.jsonl', items)
    with open('arms_final.jsonl', 'w', encoding='utf-8') as f:
        for k, a in res['A'].items():
            fin = resC.get(k) if k in dis else a
            fin = fin or a or res['B'].get(k) or {}
            f.write(json.dumps(dict(doc_id=k, pmid=byid[k]['pmid'], text_source=byid[k]['text_source'], adjudicated=k in dis, final=fin), ensure_ascii=False) + '\n')
    log['C'] = dict(trials_adjudicated=len(dis), minutes=round((time.time() - t0) / 60, 1))
    json.dump(log, open('arms_log.json', 'w'), indent=1)
    open('arms_done.flag', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S'))
    print(json.dumps(log, indent=1))
    print('ALL DONE')
