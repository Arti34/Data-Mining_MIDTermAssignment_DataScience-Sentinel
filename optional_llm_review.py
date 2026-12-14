"""Optional Ollama advisory review. Does not participate in the scored experiment."""
import argparse, json, urllib.request
from pathlib import Path
from sentinel import ROOT

def build_payload(model):
    skill=(ROOT/'skills/critic/SKILL.md').read_text(encoding='utf-8')
    evidence=json.loads((ROOT/'artifacts/critic_report.json').read_text())
    # This file contains only Boolean checks and no holdout performance or labels.
    prompt=f'Review the deterministic checks using the skill below. Return a JSON object with decision (GO or STOP), risks and explanation. Never claim an unobserved test or override a STOP. This is advisory only.\n{skill}\nEvidence: {json.dumps(evidence)}'
    return {'model':model,'prompt':prompt,'stream':False,'format':'json','options':{'temperature':0}}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',default='qwen3:1.7b'); a=p.parse_args()
    try:
        request=urllib.request.Request('http://localhost:11434/api/generate',data=json.dumps(build_payload(a.model)).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=120) as r: result=json.loads(r.read())
        advisory=json.loads(result['response']); assert advisory['decision'] in ['GO','STOP']
        out=ROOT/'artifacts/optional_llm_review.json'; out.write_text(json.dumps({'advisory_only':True,'model':a.model,'review':advisory},indent=2)); print(out)
    except Exception as e: raise SystemExit(f'Optional local review unavailable: {e}. Core result unchanged.')
