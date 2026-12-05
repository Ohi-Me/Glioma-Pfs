"""Main-model extraction for the Europe PMC records and the survival and risk-of-bias fields (reduced context, for smaller GPUs).
(a) Europe PMC records: one extraction pass on title + abstract (+ the first part of the full text when available), same fields
    and prompt as the main pipeline (pass A). Written as epmc/llm_{kind}_final.jsonl (single pass, flagged in 'pass').
(b) Overall-survival and risk-of-bias fields only for the documents that matter: included phase II trials, randomised trials in
    recurrent disease, and Europe PMC records found eligible in (a). Written as extra/extra_{kind}.jsonl.
Resumable: documents already written are skipped."""
import importlib.util
import json
import os
import sys
import time

sys.path.insert(0, '../phase23')
import llm_extract as M  # noqa: E402  (F2, FR, SYS, prompt, parse; vllm is imported there)

spec = importlib.util.spec_from_file_location('llm_extra', 'extra/llm_extra.py')
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
from vllm import LLM, SamplingParams  # noqa: E402

MODEL = os.environ.get('LLM_MODEL', 'Qwen3.8-27B-FP8')
MAXLEN = int(os.environ.get('LLM_MAXLEN', '6144'))
DOC_TOK = int(os.environ.get('DOC_TOK', '3500'))


def rj(fn):
    return [json.loads(x) for x in open(fn, encoding='utf-8')] if os.path.exists(fn) else []


def norm(x):
    return '' if x is None else str(x).strip().lower()


if __name__ == '__main__':
    t0 = time.time()
    llm = LLM(model=MODEL, max_model_len=MAXLEN, gpu_memory_utilization=float(os.environ.get('LLM_GPU_UTIL', '0.80')),
              max_num_seqs=int(os.environ.get('LLM_SEQS', '12')), cpu_offload_gb=float(os.environ.get('LLM_CPU_OFFLOAD_GB', '0')),
              kv_cache_dtype='fp8', enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0, max_tokens=1200)
    print('model loaded', round(time.time() - t0), 's', flush=True)

    def cut(text):
        ids = tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= DOC_TOK else tok.decode(ids[:DOC_TOK]) + ' [truncated]'

    def run(fn, items, meta):
        have = {j['doc_id'] for j in rj(fn)}
        todo = [(d, c) for d, c in items if d['doc_id'] not in have]
        print(fn, 'todo', len(todo), flush=True)
        for i in range(0, len(todo), 24):
            part = todo[i:i + 24]
            outs = llm.chat([c for _, c in part], sp, chat_template_kwargs={'enable_thinking': False}, use_tqdm=False)
            with open(fn, 'a', encoding='utf-8') as f:
                for (d, _), o in zip(part, outs):
                    r = o.outputs[0].text
                    f.write(json.dumps(meta(d, r), ensure_ascii=False) + '\n')
            print(fn, min(i + 24, len(todo)), '/', len(todo), round((time.time() - t0) / 60, 1), 'min', flush=True)

    # (a) Europe PMC records, single pass
    E = rj('epmc/docs.jsonl')
    for kind, fields in (('phase2', M.F2), ('rand', M.FR)):
        ds = [d for d in E if d['kind'] == kind]
        conv = [(d, [{'role': 'system', 'content': M.SYS}, {'role': 'user', 'content': M.prompt(fields, cut(d['text']), 'A')}]) for d in ds]
        run(f'epmc/llm_{kind}_final.jsonl', conv,
            lambda d, r: dict(doc_id=d['doc_id'], pmid=d['pmid'], text_source=d['text_source'], adjudicated_fields=[], **{'pass': 'A only'},
                              final=M.parse(r) or {}))

    # (b) extra fields for the documents that matter
    import csv
    inc = {'p2_' + str(r['pmid']) for r in csv.DictReader(open('../phase23/p23_trials.csv', encoding='utf-8')) if str(r['inc']) == 'True'}
    rec = {j['doc_id'] for j in rj('../phase23/llm_rand_final.jsonl')
           if norm(j['final'].get('setting')) == 'recurrent' and norm(j['final'].get('is_randomized')) == 'true'}
    e_inc = {j['doc_id'] for j in rj('epmc/llm_phase2_final.jsonl') if norm(j['final'].get('include')) == 'true'}
    e_rec = {j['doc_id'] for j in rj('epmc/llm_rand_final.jsonl')
             if norm(j['final'].get('setting')) == 'recurrent' and norm(j['final'].get('is_randomized')) == 'true'}
    keep = inc | rec | e_inc | e_rec
    docs = [d for d in rj('../phase23/docs.jsonl') + E if d['doc_id'] in keep]
    print('extra fields for', len(docs), 'documents', flush=True)
    for kind, fields in (('phase2', X.F2), ('rand', X.FR)):
        ds = [d for d in docs if d['kind'] == kind]
        conv = [(d, [{'role': 'system', 'content': X.SYS}, {'role': 'user', 'content': X.prompt(fields, cut(d['text']))}]) for d in ds]
        run(f'extra/extra_{kind}.jsonl', conv,
            lambda d, r: dict(doc_id=d['doc_id'], pmid=d['pmid'], text_source=d['text_source'], raw=r, parsed=X.parse(r)))
    open('qwen_small_done.flag', 'w').write(time.strftime('%F %T'))
    print('DONE', round((time.time() - t0) / 60, 1), 'min', flush=True)
