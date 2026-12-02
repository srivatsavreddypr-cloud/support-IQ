import { ArrowRight, ArrowUpRight, BookOpen, Check, ChevronRight, FileText, FlaskConical, MessageSquare, ShieldCheck } from 'lucide-react';
import { human, percent, type Snapshot } from './api';

type Props = {
  data: Snapshot | null;
  company: string;
  onStart: () => void;
  onReplay: (query: string) => void;
  onModels: () => void;
  onKnowledge: () => void;
};

export function CompanyOverview({ data, company, onStart, onReplay, onModels, onKnowledge }: Props) {
  const example = data?.replays.find(({ result }) => result.citations.length > 0);
  const source = example?.result.evidence.find(doc => example.result.citations.includes(doc.id));
  const runs = data?.models.runs ?? [];
  const leaders = [...runs].sort((a, b) => b.macro_f1 - a.macro_f1).slice(0, 4);

  return <section className="company-overview">
    <header className="company-heading"><div><p>{company}</p><h1>Operations overview</h1></div><button className="btn primary" onClick={onStart}><MessageSquare size={16}/> Open resolution desk</button></header>
    {example && <article className="case-feature">
      <div className="case-copy"><span className="feature-label"><span/> RECORDED RESOLUTION</span><h2>{source?.title ?? human(example.result.prediction.intent)}</h2><p>“{example.query}”</p><button onClick={() => onReplay(example.query)}>Inspect resolution <ArrowRight size={16}/></button></div>
      <div className="case-map"><div className="map-node"><span className="map-icon"><MessageSquare size={18}/></span><div><small>Detected intent</small><strong>{human(example.result.prediction.intent)}</strong></div></div><div className="map-connector"/><div className="map-node lower-node"><span className="map-icon"><FileText size={18}/></span><div><small>Cited policy</small><strong>{source?.id} · {source?.category}</strong></div><Check size={16}/></div></div>
    </article>}
    <div className="company-section-title"><h2>Workspace metrics</h2><span>Saved experiment results</span></div>
    <div className="company-kpis">{[
      ['Classifier macro-F1', percent(data?.models.calibrated_winner?.macro_f1), data?.models.winner ?? 'No trained model'],
      ['Completed experiments', String(runs.length), runs.filter(r => r.family === 'Classical ML').length + ' classical ML runs'],
      ['Held-out queries', Number(data?.models.test_samples ?? 0).toLocaleString(), 'BANKING77 test set'],
      ['Policy documents', String(data?.knowledge.length ?? 0), 'Fictional service handbook'],
    ].map(([label, value, detail]) => <div key={label}><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>)}</div>
    <div className="company-panels"><section className="company-panel"><header><div className="panel-heading"><FlaskConical size={18}/><h2>Model benchmarks</h2></div><button onClick={onModels} aria-label="View all model benchmarks"><ArrowUpRight size={18}/></button></header><div className="benchmark-caption">Model <span>Test macro-F1</span></div>{leaders.map(run => <div className="leader" key={run.name}><div><strong>{run.name}</strong><span>{percent(run.macro_f1)}</span></div><div className="leader-track"><i style={{width: percent(run.macro_f1)}}/></div></div>)}<button className="panel-link" onClick={onModels}>Compare all experiments <ArrowRight size={14}/></button></section>
    <section className="company-panel"><header><div className="panel-heading"><BookOpen size={18}/><h2>Policy handbook</h2></div><button onClick={onKnowledge} aria-label="Browse all policies"><ArrowUpRight size={18}/></button></header><p className="policy-intro">Source documents used by the resolution desk.</p>{(data?.knowledge ?? []).slice(0,3).map(doc => <div className="policy-preview" key={doc.id}><span><FileText size={16}/></span><div><small>{doc.id} / {doc.category}</small><strong>{doc.title}</strong></div></div>)}<button className="panel-link" onClick={onKnowledge}>Browse the handbook <ArrowRight size={14}/></button></section></div>
    <div className="company-section-title"><h2>Example cases</h2><span><ShieldCheck size={13}/> Recorded pipeline runs</span></div><div className="case-list">{data?.replays.slice(0,4).map(({query,result}) => <button key={query} onClick={()=>onReplay(query)}><span className="case-list-icon"><MessageSquare size={16}/></span><span>{query}</span><small>{human(result.status)}</small><ChevronRight size={15}/></button>)}</div>
  </section>;
}
