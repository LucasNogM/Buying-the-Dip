from pathlib import Path
import json,html,math
ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=(ROOT/'templates/index-report.html').read_text(encoding='utf-8')
registry=json.loads((ROOT/'data/reports/indexes.json').read_text(encoding='utf-8'))
def pct(x): return f'{x*100:.2f}%'
def signed_pp(x): return f'{x*100:+.2f}'

def quantile(values,q):
 values=sorted(values);pos=(len(values)-1)*q;low=math.floor(pos);high=math.ceil(pos)
 return values[low]*(high-pos)+values[high]*(pos-low) if high!=low else values[low]
def build_distributions(windows):
 specs={'peak_low':('Peak-based','annual_alpha_theoretical'),'peak_trigger':('Peak-based','annual_alpha_implementable'),'window_low':('Fixed-window','annual_alpha_theoretical'),'window_trigger':('Fixed-window','annual_alpha_implementable')}
 vals={key:[float(w[field]) for w in windows if w['strategy_family']==family and w.get(field) is not None] for key,(family,field) in specs.items()}
 all_values=[v for group in vals.values() for v in group];low=min(all_values);high=max(all_values);bins=26;step=(high-low)/bins or 1
 result={'low':low,'high':high,'bins':bins,'methods':{}}
 for key,values in vals.items():
  counts=[0]*bins
  for value in values: counts[min(bins-1,int((value-low)/step))]+=1
  result['methods'][key]={'counts':counts,'count':len(values),'p10':quantile(values,.1),'median':quantile(values,.5),'p90':quantile(values,.9),'positive_rate':sum(v>0 for v in values)/len(values)}
 return result

def render(item):
 folder=ROOT/'data/reports'/item['slug']
 summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
 sim=json.loads((folder/'simulation.json').read_text(encoding='utf-8'))['sim']
 windows=json.loads((folder/'windows.json').read_text(encoding='utf-8'))['windows']
 distributions=build_distributions(windows)
 (folder/'simulation.json').write_text(json.dumps({'sim':sim,'distributions':distributions},separators=(',',':')),encoding='utf-8')
 comparisons={x['id']:x for x in summary['comparisons']}
 dca=next(x for x in summary['strategies'] if x['id']=='dca')['annualized']
 fixed=next(x for x in windows if x['strategy_family']=='Fixed-window')
 fixed_windows=[x for x in windows if x['strategy_family']=='Fixed-window']
 win_rate=sum(bool(x['implementable_win']) for x in fixed_windows)/len(fixed_windows)
 text={
 '@@SLUG@@':item['slug'],'@@NAME@@':item['name'],'@@REGION@@':item['region'],
 '@@MARKET@@':item['market_adjective']+' market','@@SYMBOL@@':summary['meta']['symbol'],
 '@@START@@':summary['meta']['start'],'@@END@@':summary['meta']['end'],
 '@@DCA_RETURN@@':pct(dca),'@@FIXED_ALPHA@@':f'{comparisons["window_trigger"]["annual_alpha"]*100:+.2f}%',
 '@@FIXED_WINRATE@@':pct(win_rate),'@@WINDOW_COUNT@@':str(len(windows)),'@@AGG_COUNT@@':str(len(sim))}
 peak_low=comparisons['peak_low']['annual_alpha'];fixed_low=comparisons['window_low']['annual_alpha'];peak_trigger=comparisons['peak_trigger']['annual_alpha'];fixed_trigger=comparisons['window_trigger']['annual_alpha']
 text['@@CONCLUSION_ONE@@']=f'Across the analyzed period, Peak-based BtD (Hindsight low) had alpha of {signed_pp(peak_low)} percentage points per year; Fixed-window BtD (Hindsight low) had {signed_pp(fixed_low)} percentage points per year.'
 text['@@CONCLUSION_TWO@@']=f'The Peak-based 5% trigger had alpha of {signed_pp(peak_trigger)} pp per year versus DCA; the Fixed-window 5% trigger had {signed_pp(fixed_trigger)} pp.'
 text['@@CONCLUSION_THREE@@']=f'The Fixed-window 5% trigger beat DCA in {pct(win_rate)} of simulated windows. That is {"above" if win_rate>.5 else "below"} half, so its advantage {"repeated in most" if win_rate>.5 else "did not repeat in most"} tested settings.'
 page=TEMPLATE
 for key,value in text.items(): page=page.replace(key,html.escape(str(value),quote=True))
 assert '@@' not in page,(item['slug'],'unresolved template field')
 (ROOT/'pages'/f'{item["slug"]}.html').write_text(page,encoding='utf-8')
 print(f'Built {item["slug"]}.html')
for entry in registry: render(entry)
