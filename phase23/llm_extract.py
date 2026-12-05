"""Model-assisted screening and data extraction, two independent passes.
Model: Qwen3.8-27B-FP8 (local weights, vLLM offline, greedy decoding, thinking disabled).
Pass A and pass B use differently worded instructions (B asks for the supporting quotations first), so that the two passes
act as independent extractions; every field where they disagree is listed for human adjudication.
Model output is a pre-fill for the human reviewers, not a final value.
Reads docs.jsonl. Writes llm_phase2_passA.jsonl, llm_phase2_passB.jsonl, llm_rand_passA.jsonl, llm_rand_passB.jsonl,
llm_agreement.csv and llm_log.json."""
import csv
import json
import os
import sys
import time

from vllm import LLM, SamplingParams

MODEL = os.environ.get('LLM_MODEL', 'Qwen3.8-27B-FP8')
MAXLEN = int(os.environ.get('LLM_MAXLEN', '20480'))
DOC_TOK = MAXLEN - 3000

F2 = {
    'is_trial_report': 'true if the text reports results of a prospective clinical trial, else false',
    'phase': 'one of "I/II", "II", "II/III", "III", "other"',
    'design': 'one of "single-arm", "non-randomized multi-arm", "randomized", "other"',
    'population': 'one of "recurrent glioblastoma", "recurrent high-grade glioma (mixed grades)", "recurrent anaplastic glioma", "newly diagnosed", "pediatric", "other"',
    'include': 'true only if: adult phase II (or I/II with a phase II part) trial, not randomized, in recurrent glioblastoma or recurrent high-grade glioma, reporting 6-month progression-free survival',
    'exclusion_reason': 'short reason if include is false, else null',
    'agents': 'list of investigational agents or interventions, generic names, lower case',
    'backbone': 'list of standard agents given with them (e.g. bevacizumab, temozolomide, lomustine), lower case',
    'n_enrolled': 'number of patients enrolled or treated (integer) or null',
    'n_glioblastoma': 'number of glioblastoma patients (integer) or null',
    'pfs6_percent': '6-month progression-free survival in percent for the glioblastoma cohort (or whole cohort if not separated), number or null',
    'pfs6_ci': '95% confidence interval of PFS6 as text, or null',
    'primary_endpoint': 'the primary endpoint as stated, or null',
    'primary_endpoint_met': 'one of "yes", "no", "unclear"',
    'authors_conclusion': 'one of "promising", "not promising", "mixed"',
    'historical_benchmark_percent': 'historical control or target PFS6 value used for the design or comparison (number) or null',
    'historical_benchmark_source': 'citation or name of the historical control (e.g. Lamborn/Wong NABTC, Ballman NCCTG) or null',
    'mri_interval_weeks': 'planned interval between tumour assessments in weeks (number) or null',
    'response_criteria': 'one of "Macdonald", "RANO", "mRANO", "iRANO", "RANO 2.0", "RECIST", "other", "not stated"',
    'confirmation_required': 'whether progression had to be confirmed by a later scan: "yes", "no", "not stated"',
    'reader': 'who determined progression: "investigator/local", "central/independent", "both", "not stated"',
    'progression_date_definition': 'how the progression date was defined if stated, else null',
    'quote_pfs6': 'exact short quotation (max 40 words) supporting pfs6_percent, or null',
    'quote_schedule': 'exact short quotation (max 40 words) supporting mri_interval_weeks, or null'}
FR = {
    'is_randomized': 'true if patients were randomly assigned, else false',
    'phase': 'one of "II", "II/III", "III", "other"',
    'setting': 'one of "recurrent", "newly diagnosed", "other"',
    'experimental_agents': 'list of agents in the experimental arm(s), generic names, lower case',
    'control': 'control arm treatment as text',
    'n_randomized': 'number randomized (integer) or null',
    'primary_endpoint': 'the primary endpoint as stated, or null',
    'primary_endpoint_met': 'one of "yes", "no", "unclear"',
    'os_hr': 'hazard ratio for overall survival (experimental vs control), number or null',
    'pfs_hr': 'hazard ratio for progression-free survival, number or null',
    'quote_primary_result': 'exact short quotation (max 40 words) stating the primary result, or null'}

SYS = 'You extract data from clinical trial reports. Use only what the text states; never guess. Answer with one JSON object and nothing else.'


def prompt(fields, text, variant):
    spec = '\n'.join(f'- "{k}": {v}' for k, v in fields.items())
    if variant == 'A':
        return (f'Read the trial report below and fill in these fields:\n{spec}\n\nReport:\n"""\n{text}\n"""\n\n'
                'Return one JSON object with exactly these keys.')
    keys = [k for k in fields if k.startswith('quote')] + [k for k in fields if not k.startswith('quote')]
    spec = '\n'.join(f'- "{k}": {fields[k]}' for k in keys)
    return (f'Report:\n"""\n{text}\n"""\n\nFirst locate the sentences that state the results and methods, then record them as quotations, '
            f'then derive each value only from the text. Fields, in this order:\n{spec}\nIf a value is not reported, use null or "not stated". '
            'Output a single JSON object with these keys.')


def parse(s):
    s = s.split('</think>')[-1].strip()
    i = s.find('{')
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(s[i:])[0]
    except Exception:
        return None


if __name__ == '__main__':   # vLLM starts worker processes with spawn, which re-imports this file
    docs = [json.loads(x) for x in open('docs.jsonl', encoding='utf-8')]
    if len(sys.argv) > 1:
        docs = docs[:int(sys.argv[1])]
    t0 = time.time()
    llm = LLM(model=MODEL, max_model_len=MAXLEN, gpu_memory_utilization=float(os.environ.get('LLM_GPU_UTIL', '0.92')),
              max_num_seqs=int(os.environ.get('LLM_SEQS', '16')), cpu_offload_gb=float(os.environ.get('LLM_CPU_OFFLOAD_GB', '0')),
              kv_cache_dtype='fp8', enforce_eager=True, trust_remote_code=True, quantization=os.environ.get('LLM_QUANT') or None)
    tok = llm.get_tokenizer()
    print('model loaded', round(time.time() - t0), 's', flush=True)


    def cut(text):
        ids = tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= DOC_TOK else tok.decode(ids[:DOC_TOK]) + ' [truncated]'


    sp = SamplingParams(temperature=0, max_tokens=1800)
    sp_retry = SamplingParams(temperature=0.3, max_tokens=1800, seed=1)
    CHUNK = int(os.environ.get('LLM_CHUNK', '24'))
    DEADLINE = float(os.environ.get('LLM_DEADLINE', '0')) or float('inf')   # epoch seconds; stop between chunks after this


    def done_ids(fn):
        return {json.loads(x)['doc_id'] for x in open(fn, encoding='utf-8')} if os.path.exists(fn) else set()


    def run_chunked(fn, items, extra):
        """items: list of (doc, conversation). Appends one line per doc to fn; skips docs already there (resume)."""
        have = done_ids(fn)
        todo = [(d, c) for d, c in items if d['doc_id'] not in have]
        print(fn, 'already', len(have), 'todo', len(todo), flush=True)
        for i in range(0, len(todo), CHUNK):
            if time.time() > DEADLINE:
                print('deadline reached; stopping to resume in the next run', flush=True)
                sys.exit(10)
            part = todo[i:i + CHUNK]
            outs = llm.chat([c for _, c in part], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
            raw = [o.outputs[0].text for o in outs]
            bad = [j for j, r in enumerate(raw) if parse(r) is None]
            if bad:
                outs2 = llm.chat([part[j][1] for j in bad], sp_retry, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
                for j, o in zip(bad, outs2):
                    raw[j] = o.outputs[0].text
            with open(fn, 'a', encoding='utf-8') as f:
                for (d, _), r in zip(part, raw):
                    f.write(json.dumps(dict(doc_id=d['doc_id'], pmid=d['pmid'], text_source=d['text_source'], raw=r, parsed=parse(r), **extra(d)), ensure_ascii=False) + '\n')
            print(fn, min(i + CHUNK, len(todo)), '/', len(todo), round((time.time() - t0) / 60, 1), 'min', flush=True)


    def read(fn):
        return {j['doc_id']: j for j in map(json.loads, open(fn, encoding='utf-8'))}


    res, log = {}, {}
    for kind, fields in (('phase2', F2), ('rand', FR)):
        ds = [d for d in docs if d['kind'] == kind]
        for v in ('A', 'B'):
            fn = f'llm_{kind}_pass{v}.jsonl'
            run_chunked(fn, [(d, [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': prompt(fields, cut(d['text']), v)}]) for d in ds],
                        lambda d, v=v: {'pass': v})
            res[(kind, v)] = {k: j['parsed'] for k, j in read(fn).items()}
            log[f'{kind}_{v}'] = dict(n=len(ds), parsed=sum(x is not None for x in res[(kind, v)].values()), minutes=round((time.time() - t0) / 60, 1))
            print(kind, v, log[f'{kind}_{v}'], flush=True)


    def norm(x):
        if isinstance(x, list):
            return '|'.join(sorted(str(y).strip().lower() for y in x))
        if isinstance(x, float) and x.is_integer():
            x = int(x)
        return '' if x is None else str(x).strip().lower()


    # pass C: model adjudication of the fields on which A and B disagree (re-reads the text with both answers shown)
    for kind, fields in (('phase2', F2), ('rand', FR)):
        ds = {d['doc_id']: d for d in docs if d['kind'] == kind}
        todo, items, DIS = [], [], {}
        for did, a in res[(kind, 'A')].items():
            b = res[(kind, 'B')].get(did)
            dis = [k for k in fields if not k.startswith('quote') and (a is None or b is None or norm(a.get(k)) != norm(b.get(k)))]
            if dis:
                sub = {k: fields[k] for k in dis}
                ask = (f'Report:\n"""\n{cut(ds[did]["text"])}\n"""\n\nTwo independent extractions of this report disagree.\n'
                       + '\n'.join(f'- "{k}" ({sub[k]}): extraction 1 = {json.dumps((a or {}).get(k))}; extraction 2 = {json.dumps((b or {}).get(k))}' for k in dis)
                       + '\nRe-read the report and give the correct value for each of these fields only, using null or "not stated" when the report does not say. '
                         'Output one JSON object with these keys.')
                todo.append((did, dis))
                DIS[did] = dis
                items.append((ds[did], [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': ask}]))
        fnc = f'llm_{kind}_passC.jsonl'
        run_chunked(fnc, items, lambda d: {'pass': 'C', 'fields': DIS[d['doc_id']]})
        adj = {k: (DIS[k], j['parsed'] or {}) for k, j in read(fnc).items() if k in DIS}
        with open(f'llm_{kind}_final.jsonl', 'w', encoding='utf-8') as f:
            for did, a in res[(kind, 'A')].items():
                fin = dict(a or res[(kind, 'B')].get(did) or {})
                dis, c = adj.get(did, ([], {}))
                for k in dis:
                    fin[k] = c.get(k)
                f.write(json.dumps(dict(doc_id=did, pmid=ds[did]['pmid'], text_source=ds[did]['text_source'], adjudicated_fields=dis, final=fin), ensure_ascii=False) + '\n')
        log[f'{kind}_C'] = dict(docs_adjudicated=len(todo), fields_adjudicated=sum(len(x) for _, x in todo), minutes=round((time.time() - t0) / 60, 1))
        print(kind, 'C', log[f'{kind}_C'], flush=True)

    n_dis = 0
    with open('llm_agreement.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['doc_id', 'kind', 'field', 'pass_A', 'pass_B', 'agree'])
        for kind, fields in (('phase2', F2), ('rand', FR)):
            for did, a in res[(kind, 'A')].items():
                b = res[(kind, 'B')].get(did)
                for k in fields:
                    if k.startswith('quote'):
                        continue
                    va, vb = norm((a or {}).get(k)), norm((b or {}).get(k))
                    ag = va == vb and a is not None and b is not None
                    n_dis += not ag
                    w.writerow([did, kind, k, va, vb, int(ag)])
    log['disagreements'] = n_dis
    log['minutes_total'] = round((time.time() - t0) / 60, 1)
    json.dump(log, open('llm_log.json', 'w'), indent=1)
    open('llm_done.flag', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S'))
    print(json.dumps(log, indent=1))
    print('ALL DONE')
