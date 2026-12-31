"""Exercise post-prediction filtering, resampling and atomic failure at the budget."""
import json
import pandas as pd
import pytest
from mdramp import release_cli as cli


@pytest.mark.parametrize('budget,success', [(65, True), (64, False)])
def test_inclusive_gate_and_resampling(tmp_path, monkeypatch, budget, success):
    out = tmp_path/'results'
    # First 64 proposals: exactly one passes, although all other scores rank higher.
    args = cli.parser().parse_args(['generate','--model','fixture.json','--count','2','--pool-multiplier','1',
        '--max-proposals',str(budget),'--output-dir',str(out),'--details'])
    gen = tmp_path/'generator.pt'
    gen.touch()
    monkeypatch.setattr(cli,'resolve_model',lambda _: dict(checkpoint=True,generator=gen,config={}))
    monkeypatch.setattr('src.generation.cli.load',lambda *a:(None,{}))
    monkeypatch.setattr('src.selection.filters.passes_guardrails',lambda s:(True,'valid'))
    ids = iter(range(65))
    monkeypatch.setattr('mdramp.batched_sample.draw',lambda m,n,*a,**kw:[str(next(ids)) for _ in range(n)])
    class Runtime:
        hashes={}
        def verify(self): pass
        def predict(self,f):
            mic = f.sequence.map(lambda s: {'0':64.0,'1':float('nan'),'2':float('inf'),'3':0.,'64':2.}.get(s,64.00001))
            return f.assign(predicted_mic=mic,R_t=f.sequence.map(lambda s: 0.9 if s=='0' else 0.1))
    monkeypatch.setattr('mdramp.release_runtime.load_runtime',lambda _:Runtime())
    if not success:
        with pytest.raises(ValueError,match='Only 1 eligible'):
            cli.run_generate(args)
        assert not out.exists()
        return
    cli.run_generate(args)
    for name in ['candidates.csv','details.csv']:
        rows=pd.read_csv(out/name,dtype={'sequence':str})
        assert rows.sequence.tolist()==['64','0']
        assert rows.predicted_mic.le(64).all()
        assert rows.predicted_mic.is_monotonic_increasing
    assert json.loads((out/'run.json').read_text())['proposals']==65
