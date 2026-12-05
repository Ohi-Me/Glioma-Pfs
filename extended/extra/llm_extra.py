"""Extra fields for every document - overall survival (surrogacy analysis) and risk-of-bias items
(MINORS-type for single-arm phase II, RoB 2-type for randomised trials). One pass with the same local model as the main extraction;
every value is stored with a supporting quotation. These are pre-fills for human checking.
Reads ../../phase23/docs.jsonl and ../epmc/docs.jsonl; writes extra_phase2.jsonl, extra_rand.jsonl"""
import json
import os
import sys
import time

from vllm import LLM, SamplingParams

MODEL = os.environ.get('LLM_MODEL', 'Qwen3.8-27B-FP8')
MAXLEN = int(os.environ.get('LLM_MAXLEN', '20480'))
DOC_TOK = MAXLEN - 2500
YNS = 'one of "yes", "no", "not stated"'
F2 = {
    'median_os_months': 'median overall survival in months for the glioblastoma cohort (or whole cohort), number or null',
    'os12_percent': 'overall survival at 12 months in percent, number or null',
    'median_pfs_months': 'median progression-free survival in months, number or null',
    'pfs6_percent': '6-month progression-free survival in percent, number or null',
    'n_enrolled': 'number of patients enrolled or treated (integer) or null',
    'clearly_stated_aim': YNS,
    'prospective_protocol_or_registration': 'trial registration number (e.g. NCT...) or "prospective protocol" if stated, else "not stated"',
    'consecutive_or_all_eligible_enrolled': YNS,
    'endpoints_prespecified': YNS,
    'unbiased_assessment': 'whether progression was assessed centrally/independently or blinded: "yes", "no", "not stated"',
    'follow_up_adequate': 'whether follow-up was long enough to assess PFS at 6 months for all patients: "yes", "no", "not stated"',
    'loss_to_follow_up_under_5pct': YNS,
    'sample_size_calculation': YNS,
    'industry_funding': YNS,
    'quote_os': 'exact short quotation (max 40 words) supporting the overall survival values, or null'}
FR = {
    'median_os_experimental': 'median overall survival in months in the experimental arm, number or null',
    'median_os_control': 'median overall survival in months in the control arm, number or null',
    'median_pfs_experimental': 'median progression-free survival in months, experimental arm, number or null',
    'median_pfs_control': 'median progression-free survival in months, control arm, number or null',
    'pfs6_experimental': '6-month PFS in percent, experimental arm, number or null',
    'pfs6_control': '6-month PFS in percent, control arm, number or null',
    'random_sequence_described': YNS,
    'allocation_concealment_described': YNS,
    'blinding': 'one of "double-blind", "single-blind", "open-label", "not stated"',
    'outcome_assessment_central_or_blinded': YNS,
    'intention_to_treat': YNS,
    'attrition_reported': YNS,
    'registration_number': 'trial registration number if stated, else "not stated"',
    'industry_funding': YNS,
    'quote_os': 'exact short quotation (max 40 words) supporting the overall survival values, or null'}
SYS = 'You extract data from clinical trial reports. Use only what the text states; never guess. Answer with one JSON object and nothing else.'


def prompt(fields, text):
    spec = '\n'.join(f'- "{k}": {v}' for k, v in fields.items())
    return f'Read the trial report below and fill in these fields:\n{spec}\n\nReport:\n"""\n{text}\n"""\n\nReturn one JSON object with exactly these keys.'


def parse(s):
    s = s.split('</think>')[-1].strip()
    i = s.find('{')
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(s[i:])[0]
    except Exception:
        return None


if __name__ == '__main__':
    docs = []
    for fn in ('../../phase23/docs.jsonl', '../epmc/docs.jsonl'):
        if os.path.exists(fn):
            docs += [json.loads(x) for x in open(fn, encoding='utf-8')]
    t0 = time.time()
    llm = LLM(model=MODEL, max_model_len=MAXLEN, gpu_memory_utilization=float(os.environ.get('LLM_GPU_UTIL', '0.92')),
              max_num_seqs=int(os.environ.get('LLM_SEQS', '16')), cpu_offload_gb=float(os.environ.get('LLM_CPU_OFFLOAD_GB', '0')),
              kv_cache_dtype='fp8', enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0, max_tokens=1500)
    DEADLINE = float(os.environ.get('LLM_DEADLINE', '0')) or float('inf')

    def cut(text):
        ids = tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= DOC_TOK else tok.decode(ids[:DOC_TOK]) + ' [truncated]'

    for kind, fields in (('phase2', F2), ('rand', FR)):
        fn = f'extra_{kind}.jsonl'
        have = {json.loads(x)['doc_id'] for x in open(fn, encoding='utf-8')} if os.path.exists(fn) else set()
        todo = [d for d in docs if d['kind'] == kind and d['doc_id'] not in have]
        print(kind, 'todo', len(todo), flush=True)
        for i in range(0, len(todo), 24):
            if time.time() > DEADLINE:
                sys.exit(10)
            part = todo[i:i + 24]
            conv = [[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': prompt(fields, cut(d['text']))}] for d in part]
            outs = llm.chat(conv, sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
            with open(fn, 'a', encoding='utf-8') as f:
                for d, o in zip(part, outs):
                    r = o.outputs[0].text
                    f.write(json.dumps(dict(doc_id=d['doc_id'], pmid=d['pmid'], text_source=d['text_source'], raw=r, parsed=parse(r)), ensure_ascii=False) + '\n')
            print(kind, min(i + 24, len(todo)), '/', len(todo), round((time.time() - t0) / 60, 1), 'min', flush=True)
    open('extra_done.flag', 'w').write(time.strftime('%F %T'))
