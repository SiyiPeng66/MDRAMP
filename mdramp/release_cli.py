"""Release interface for explicitly selected local model bundles."""
import argparse,json,datetime,math,os
from pathlib import Path
import pandas as pd
import torch
from mdramp.release_assets import model_path,resolve_model,ROOT
from mdramp.input_formats import read_sequences
from mdramp.calibration_train import fresh_output
from src.score.reporting import score_semantics

def _model_argument(value):
 try:
  model_path(value)
 except ValueError as exc:
  raise argparse.ArgumentTypeError(str(exc)) from exc
 return value

def parser():
 p=argparse.ArgumentParser(description='MDRAMP — local model bundles',
                           epilog='See python main.py train --help for research subcommands and python main.py analyze --help for coverage and archived outcomes.')
 subs=p.add_subparsers(dest='action',required=True)
 for name in ['calibrate','predict','generate']:
  q=subs.add_parser(name);q.add_argument('--device',choices=['cpu','cuda'],default='cpu');q.add_argument('--output-dir');q.add_argument('--threads',type=int,default=2);q.add_argument('--seed',type=int,default=11)
  q.add_argument('--model',required=True,type=_model_argument,metavar='PATH',help='Local model configuration (.json) or checkpoint (.pt)')
  if name in ['predict','calibrate']:q.add_argument('--input',required=True)
  if name in ['predict','generate']:q.add_argument('--details',action='store_true')
  if name=='calibrate':
   q.add_argument('--epochs',type=int,default=100);q.add_argument('--learning-rate',type=float,default=1e-4);q.add_argument('--batch-size',type=int,default=32)
   q.set_defaults(mic_divisor=1.)
  if name=='generate':
   from mdramp.generation_length import add_length_options
   add_length_options(q)
   q.add_argument('--max-mic',type=float,default=64.,help='Inclusive upper limit for predicted MIC (μg/mL; default: 64)')
   q.add_argument('--exclude',help='Optional FASTA or table of previously tested sequences')
   q.add_argument('--count',type=int,default=100);q.add_argument('--pool-multiplier',type=int,default=3);q.add_argument('--max-proposals',type=int,default=20000);q.add_argument('--temperature',type=float,default=1.);q.add_argument('--top-p',type=float,default=.95)
 return p

def run_predict(a):
 from mdramp.release_runtime import load_runtime
 f=read_sequences(a.input);bundle=resolve_model(a.model)
 if not bundle['checkpoint']:raise ValueError('The selected bundle has no quantitative MIC head')
 bundle['config']['device']=getattr(a,'device','cpu');runtime=load_runtime(bundle)
 with fresh_output(a.output_dir) as out:
  result=runtime.predict(f);result[['id','sequence','predicted_mic']].to_csv(out/'predictions.csv',index=False)
  if a.details:result.to_csv(out/'details.csv',index=False)
  runtime.verify()
  write_run(out, a, runtime.hashes, result_columns=result.columns, coverage=getattr(runtime, 'coverage', False))

def write_run(out, a, hashes, *, result_columns=(), coverage=False, **extra):
 record = {'command': a.action, 'model': getattr(a, 'model', None),
           'arguments': vars(a), 'artifact_sha256': hashes, **extra}
 exported = result_columns if getattr(a, 'details', False) else ()
 record['score_semantics'] = score_semantics('release.' + a.action, exported_columns=exported, coverage=coverage)
 (out/'run.json').write_text(json.dumps(record, indent=2))

def run_generate(a):
 from src.generation.cli import load
 from mdramp.batched_sample import draw
 from mdramp.generation_length import validate_lengths
 from src.selection.filters import passes_guardrails
 from mdramp.release_runtime import load_runtime
 validate_lengths(a.min_length,a.max_length)
 if not math.isfinite(a.max_mic) or a.max_mic<=0:raise ValueError('--max-mic must be finite and positive')
 bundle=resolve_model(a.model)
 if not bundle['checkpoint']:raise ValueError('The selected bundle has no quantitative MIC head')
 if a.count<1 or a.pool_multiplier<1 or a.max_proposals<a.count or not 0<a.top_p<=1 or not math.isfinite(a.temperature) or a.temperature<=0:raise ValueError('Invalid generation settings')
 generator=Path(bundle['generator'])
 if not generator.is_file():raise FileNotFoundError(f'Model generator asset missing: {generator}')
 model,ckpt=load(generator,getattr(a,'device','cpu'))
 if ckpt.get('conditional'):raise ValueError('Expected unconditional generator')
 known=set(read_sequences(a.exclude).sequence) if getattr(a,'exclude',None) else set();seen=set();accepted=0;scored=0;attempts=0;chunks=[]
 with fresh_output(a.output_dir) as out:
  bundle['config']['device']=getattr(a,'device','cpu');runtime=load_runtime(bundle)
  while accepted<a.count*a.pool_multiplier and attempts<a.max_proposals:
   proposals=draw(model,min(64,a.max_proposals-attempts),getattr(a,'device','cpu'),64,a.top_p,a.temperature,min_length=a.min_length,max_length=a.max_length)
   attempts+=len(proposals);selected=[]
   for s in proposals:
    if s not in seen and s not in known and passes_guardrails(s)[0]:selected.append(s)
    seen.add(s)
   for start in range(0,len(selected),32):
    seq=selected[start:start+32]
    f=pd.DataFrame({'id':[f'candidate_{scored+i+1:05}' for i in range(len(seq))],'sequence':seq})
    scored+=len(seq);pred=runtime.predict(f)
    passing=pred.loc[(pred.predicted_mic>0)&(pred.predicted_mic<=a.max_mic)&pred.R_t.map(math.isfinite)]
    if len(passing):chunks.append(passing);accepted+=len(passing)
   if attempts%512==0:print(f'{accepted} unique candidates at or below MIC {a.max_mic:g}',flush=True)
  if accepted<a.count:raise ValueError(f'Only {accepted} eligible sequences with predicted MIC <= {a.max_mic:g} from {attempts} proposals; increase --max-proposals')
  result=pd.concat(chunks).sort_values(['predicted_mic','sequence']).head(a.count).copy()
  result.insert(0,'rank',range(1,len(result)+1))
  result[['rank','id','sequence','predicted_mic','R_t']].to_csv(out/'candidates.csv',index=False);(out/'candidates.fasta').write_text(''.join(f'>{r.id}\n{r.sequence}\n' for r in result.itertuples()))
  if a.details:result.to_csv(out/'details.csv',index=False)
  runtime.verify()
  write_run(out, a, runtime.hashes, result_columns=result.columns, coverage=getattr(runtime, 'coverage', False),
            proposals=attempts, scored=scored, eligible_pool=accepted, generator=str(generator),
            method='Candidates ordered by predicted MIC from the selected model. No new training or safety certification.')

def main(argv=None):
 cli=parser()
 a=cli.parse_args(argv)
 if a.threads<1:cli.error('--threads must be a positive integer')
 if a.device=='cuda':os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
 torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
 if a.output_dir is None:a.output_dir=str(ROOT/'runs'/(a.action+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
 try:
  if a.device=='cuda':
   if not torch.cuda.is_available():raise ValueError('CUDA is unavailable. Install CUDA-enabled PyTorch and check the NVIDIA driver, or use --device cpu.')
  if a.action=='predict':run_predict(a)
  elif a.action=='generate':run_generate(a)
  elif a.action=='calibrate':
   from mdramp.release_calibration import run
   run(a)
 except (ValueError,FileNotFoundError,FileExistsError) as e:print(f'MDRAMP: {e}');return 2
 print(f'Completed: {a.output_dir}');return 0
if __name__=='__main__':raise SystemExit(main())
