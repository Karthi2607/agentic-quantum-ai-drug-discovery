import React,{useState} from 'react';
import {Panel,Metric,Table,Note,number} from './Workbench.jsx';
import rawReport from './physical_vqe_h2_v1.json?raw';
import './physical-vqe.css';
const report=JSON.parse(rawReport);
const rows=report.results;
const sci=v=>v.toExponential(3);
const E=v=>number(v,9);
const minEnergy=Math.min(...rows.map(r=>r.exact_ground_state_energy));
const SOURCE_SHA='54d29e51e650aef58bda8fe5ab581cfbbc4ad4acf94fceba5a30005442d8e47e';
export function Plot({series,xLabel,yLabel,formatX,formatY,selectedX,description}){
 const w=640,h=275,l=75,r=22,t=16,b=53;
 const points=series.flatMap(s=>s.points);
 const x0=Math.min(...points.map(p=>p[0])),x1=Math.max(...points.map(p=>p[0]));
 const low=Math.min(...points.map(p=>p[1])),high=Math.max(...points.map(p=>p[1]));
 const pad=Math.max((high-low)*.12,1e-7),y0=low-pad,y1=high+pad;
 const x=v=>l+(v-x0)/(x1-x0||1)*(w-l-r),y=v=>t+(y1-v)/(y1-y0)*(h-t-b);
 const ticks=Array.from({length:5},(_,i)=>y0+i*(y1-y0)/4);
 const xticks=[...new Set(points.map(p=>p[0]))].sort((a,b)=>a-b);
 const shownX=xticks.length<=6?xticks:Array.from({length:5},(_,i)=>Math.round(x0+i*(x1-x0)/4));
 return <><div className="pv-legend">{series.map(s=><span key={s.name}><i style={{background:s.color}}/>{s.name}</span>)}</div><svg className="pv-plot" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={description}>
 {ticks.map(v=><g key={v}><line x1={l} x2={w-r} y1={y(v)} y2={y(v)} stroke="var(--wb-border)"/><text x={l-8} y={y(v)+4} textAnchor="end">{formatY(v)}</text></g>)}
 {shownX.map(v=><g key={v}><line x1={x(v)} x2={x(v)} y1={t} y2={h-b} stroke="var(--wb-border)"/><text x={x(v)} y={h-b+18} textAnchor="middle">{formatX(v)}</text></g>)}
 <path d={`M${l},${t} V${h-b} H${w-r}`} fill="none" stroke="var(--wb-dim)"/>
 {selectedX!==undefined&&<line x1={x(selectedX)} x2={x(selectedX)} y1={t} y2={h-b} stroke="var(--wb-muted)" strokeDasharray="3 5"/>}
 {series.map(s=><g key={s.name}><polyline points={s.points.map(p=>`${x(p[0])},${y(p[1])}`).join(' ')} stroke={s.color} strokeWidth={s.width||2} strokeDasharray={s.dash} fill="none"/>{s.markers&&s.points.map(p=><circle key={p[0]} cx={x(p[0])} cy={y(p[1])} r={s.markers} fill={s.hollow?'var(--wb-bg)':s.color} stroke={s.color} strokeWidth="2"><title>{`${s.name}: ${formatX(p[0])}, ${p[1]}`}</title></circle>)}</g>)}
 <text x={(l+w-r)/2} y={h-6} textAnchor="middle">{xLabel}</text><text transform={`translate(16 ${(h-b+t)/2}) rotate(-90)`} textAnchor="middle">{yLabel}</text></svg></>;
}
function download(){
 const url=URL.createObjectURL(new Blob([rawReport],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download='physical_vqe_h2_v1.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export default function PhysicalVQEBenchmark(){
 const [selected,setSelected]=useState(1);
 const [showTerms,setShowTerms]=useState(false);
 const r=rows[selected];
 let best=Infinity;
 const running=r.optimization_history.map(h=>{best=Math.min(best,h.energy_hartree);return [h.evaluation,best]});
 const curve=[{name:'Hartree–Fock',color:'var(--wb-amber)',markers:4,points:rows.map(a=>[a.bond_length_angstrom,a.hartree_fock_energy])},{name:'Exact diagonalization',color:'var(--wb-blue)',markers:6,points:rows.map(a=>[a.bond_length_angstrom,a.exact_ground_state_energy])},{name:'VQE',color:'var(--wb-accent)',dash:'5 4',markers:3,hollow:true,points:rows.map(a=>[a.bond_length_angstrom,a.vqe_ground_state_energy])}];
 return <div className="wb-stack pv-benchmark">
 <Panel title="Physical molecular VQE · H₂" subtitle="Standalone measured reference benchmark · not a result of the selected discovery experiment" action={<button type="button" className="wb-button" onClick={download}>Export JSON</button>}>
 <Note>Electronic-structure energies in Hartree, not dimensionless descriptor scores. Ideal statevector simulation, no hardware execution. This reference dataset is bundled from the exported benchmark and is not recalculated when a discovery run changes.</Note>
 <div className="wb-grid four pv-metrics"><Metric label="Accuracy threshold met" value={`${report.passed_cases}/${report.total_cases}`} detail="Within 0.0016 Ha" tone="accent"/><Metric label="Mean absolute error" value={sci(report.mean_absolute_error_hartree)} unit="Ha"/><Metric label="Maximum absolute error" value={sci(report.max_absolute_error_hartree)} unit="Ha"/><Metric label="Circuit evaluations" value={rows.reduce((s,a)=>s+a.circuit_evaluations,0)} detail="Across three geometries"/></div>
 </Panel>
 <Panel title="Potential energy curve" subtitle="Three calculated geometries · STO-3G · Jordan–Wigner">
 <Plot series={curve} xLabel="Bond length (Å)" yLabel="Total energy (Ha)" formatX={v=>v.toFixed(2)} formatY={v=>v.toFixed(3)} selectedX={r.bond_length_angstrom} description="Hartree–Fock, exact diagonalization and VQE energies at three H2 bond lengths; VQE overlaps exact diagonalization."/>
 <p className="wb-caption">Lowest sampled energy: {E(minEnergy)} Ha at {rows.find(a=>a.exact_ground_state_energy===minEnergy).bond_length_angstrom.toFixed(2)} Å. Lines connect sampled points only; they are not additional energy calculations. Exact and VQE markers overlap within floating-point precision.</p>
 <Table headers={['Bond length (Å)','Hartree–Fock (Ha)','Exact (Ha)','VQE (Ha)','Absolute error (Ha)','Evaluations','Accuracy']}>{rows.map((a,i)=><tr key={a.bond_length_angstrom}><th scope="row"><button className="wb-link" onClick={()=>setSelected(i)}>{a.bond_length_angstrom.toFixed(2)}</button></th><td>{E(a.hartree_fock_energy)}</td><td>{E(a.exact_ground_state_energy)}</td><td>{E(a.vqe_ground_state_energy)}</td><td>{sci(a.absolute_error_hartree)}</td><td>{a.circuit_evaluations}</td><td>{a.chemical_accuracy_pass?'Met':'Not met'}</td></tr>)}</Table>
 </Panel>
 <Panel title="Inspect a geometry" subtitle="Saved optimization history and Hamiltonian coefficients">
 <div className="wb-picker" aria-label="Choose bond length">{rows.map((a,i)=><button type="button" key={i} aria-pressed={selected===i} className={selected===i?'is-selected':''} onClick={()=>setSelected(i)}><span>{a.bond_length_angstrom.toFixed(2)} Å</span><small>{a.bond_length_angstrom===.5?'Compressed':a.bond_length_angstrom===.74?'Near equilibrium':'Stretched'}</small></button>)}</div>
 <div className="wb-grid lab pv-metrics"><div className="pv-geometry"><svg viewBox="0 0 300 100" role="img" aria-label={`Two hydrogen nuclei, ${r.bond_length_angstrom} angstrom apart`}><line x1={150-r.bond_length_angstrom*60} x2={150+r.bond_length_angstrom*60} y1="40" y2="40" stroke="var(--wb-dim)" strokeWidth="3"/>{[-1,1].map(s=><g key={s}><circle cx={150+s*r.bond_length_angstrom*60} cy="40" r="18" fill="var(--wb-blue)"/><text x={150+s*r.bond_length_angstrom*60} y="45" textAnchor="middle" fill="#10202e" fontWeight="700">H</text></g>)}<text x="150" y="86" textAnchor="middle" fill="var(--wb-muted)">{r.bond_length_angstrom.toFixed(2)} Å</text></svg><p className="wb-caption">Nuclear geometry schematic, not an orbital or electron density plot.</p></div><dl className="wb-definition">{[['Qubits / electrons',`${r.qubits} / ${r.electrons}`],['Pauli terms',r.hamiltonian_terms.length],['Optimal θ (rad)',number(r.optimal_theta,9)],['Energy lowering vs HF (Ha)',E(r.hartree_fock_energy-r.vqe_ground_state_energy)],['Sector coupling max',sci(r.sector_coupling_max)],['Optimizer success',r.optimizer_success?'Yes':'No'],['VQE runtime',`${number(r.vqe_runtime_seconds*1000,2)} ms`],['Total case runtime',`${number(r.total_runtime_seconds*1000,2)} ms`]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></div>
 <h3 className="pv-subheading">Optimization trace</h3><Plot series={[{name:'Recorded evaluations',color:'var(--wb-dim)',points:r.optimization_history.map(h=>[h.evaluation,h.energy_hartree])},{name:'Best so far',color:'var(--wb-accent)',points:running},{name:'Exact reference',color:'var(--wb-blue)',dash:'4 4',points:[[1,r.exact_ground_state_energy],[r.circuit_evaluations,r.exact_ground_state_energy]]}]} xLabel="Circuit evaluation" yLabel="Total energy (Ha)" formatX={v=>String(v)} formatY={v=>v.toFixed(3)} description="Recorded variational energy evaluations, best observed energy, and exact diagonalization reference"/>
 <p className="wb-caption">The first 33 evaluations scan the angle grid; subsequent evaluations refine the best interval. Evaluation index is not optimizer iteration count.</p>
 <button type="button" className="wb-button pv-terms" aria-expanded={showTerms} onClick={()=>setShowTerms(v=>!v)}>{showTerms?'Hide':'Show'} {r.hamiltonian_terms.length} Pauli coefficients</button>
 {showTerms&&<Table headers={['Pauli operator','Coefficient (Ha)']}>{r.hamiltonian_terms.map((a,i)=><tr key={i}><th scope="row"><code>{a.operator}</code></th><td>{number(a.coefficient,12)}</td></tr>)}</Table>}
 </Panel>
 <Panel title="Benchmark provenance and scope" subtitle="Source: physical_vqe_h2_v1.json"><dl className="wb-definition">{[['Schema',report.schema],['PennyLane',report.pennylane_version],['NumPy',report.numpy_version],['SciPy',report.scipy_version],['Chemistry backend',r.chemistry_backend],['Quantum backend',r.quantum_backend],['Basis / mapping',`${r.basis} / ${r.mapping}`],['Exact sector (basis indices)',r.exact_sector_indices.join(', ')],['Source SHA-256',SOURCE_SHA]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl><Note>Agreement is against exact diagonalization of the same finite-basis Hamiltonian, not experimental accuracy. The single-parameter H₂ ansatz is especially suitable for this small system. These results do not validate electronic energies of drug-sized molecules, docking affinities, noise resilience, or quantum advantage.</Note><p className="wb-caption">Export JSON downloads the bundled original benchmark text. SHA-256 identifies the source file bytes; the bundled file is unchanged.</p></Panel>
 </div>;
}
